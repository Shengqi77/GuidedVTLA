"""GuidedVTLA simulation configuration and data transforms."""
from __future__ import annotations

import dataclasses
import functools
import os
import pathlib
from collections.abc import Sequence

import numpy as np
from typing_extensions import override

import openpi.models.model as _model
import openpi.models.tokenizer as _tokenizer
import openpi.policies.ur7e_policy as ur7e_policy
import openpi.training.config as _config
import openpi.training.optimizer as _optimizer
import openpi.training.tac_pcae_weight_loaders as tac_pcae_weight_loaders
import openpi.transforms as _transforms

import openpi.training.univtac_insert_tube_08_1_sim_config_xsq as cfg08
from openpi.models.pi0_tac_10_1_sim_seq_xsq import Pi0TacPCAE10_1SimSeqConfig

UNIVTAC_SIM_ACTION_DIM = cfg08.UNIVTAC_SIM_ACTION_DIM      # 8
ACTION_HORIZON = cfg08.ACTION_HORIZON                     # 50
CONFIG_NAME = "univtac_insert_tube_10_1_sim"
REPO_ID = cfg08.REPO_ID                                   # univtac_insert_tube_sim
OPENPI_ROOT = cfg08.OPENPI_ROOT
HF_LEROBOT_HOME = cfg08.HF_LEROBOT_HOME
MARKER_SEQ_DIR = cfg08.MARKER_SEQ_DIR                     # scalar sidecar (existing)
MARKER_FIELD_DIR = f"{HF_LEROBOT_HOME}/{REPO_ID}/marker_field_seq"   # NEW field sidecar
PI05_BASE_PARAMS = cfg08.PI05_BASE_PARAMS
INSERT_TUBE_PROMPT = cfg08.INSERT_TUBE_PROMPT


N_TAC = 5
FLOW_HW = 64
FIELD_ROWS, FIELD_COLS, FIELD_CH = 7, 18, 2               # combined left|right field per frame
FIELD_LEN_PER_FRAME = FIELD_ROWS * FIELD_COLS * FIELD_CH  # 252


@functools.lru_cache(maxsize=256)
def _load_field_seq(path: str) -> np.ndarray:
    return np.load(path)                                   # [T, 7, 18, 2] float32 方案B field


@dataclasses.dataclass(frozen=True)
class FieldSeqInject(_transforms.DataTransformFn):
    """Attach a CAUSAL N_tac window of the 方案B marker DISPLACEMENT FIELD as flat ``flow_field_seq``.

    PEEKS ``episode_index``/``frame_index`` (does NOT pop -- the REUSED ``MarkerScalarSeqInject`` runs
    AFTER this and pops them). Loads the per-episode [T,7,18,2] field sidecar, takes the causal window
    of frames ``[frame-(n_tac-1) .. frame]`` (oldest->newest; clamp <0 == FRONT-pad by repeating
    frame 0, identical to the real 10-1's FlowFieldSeqInject), flattens to [n_tac*252] and stores it
    as ``flow_field_seq``. Tolerant: absent indices / missing sidecar -> no-op (model falls back to
    the zeros field)."""

    field_dir: str
    n_tac: int = N_TAC

    def __call__(self, data: dict) -> dict:
        if "episode_index" not in data or "frame_index" not in data:
            return data
        episode_index = int(np.asarray(data["episode_index"]).reshape(-1)[0])   # PEEK (no pop)
        frame_index = int(np.asarray(data["frame_index"]).reshape(-1)[0])
        path = os.path.join(self.field_dir, f"episode_{episode_index:06d}.npy")
        if not os.path.isfile(path):
            return data
        field = _load_field_seq(path)                              # [T, 7, 18, 2]
        t_len = len(field)
        frame_index = max(0, min(frame_index, t_len - 1))
        idx = [min(max(frame_index - (self.n_tac - 1) + j, 0), t_len - 1) for j in range(self.n_tac)]
        win = np.asarray(field[idx], dtype=np.float32)            # [n_tac, 7, 18, 2] oldest->newest
        data["flow_field_seq"] = win.reshape(-1)                  # [n_tac*252]
        return data


class SimTwoCamFieldSeqInputs(cfg08.SimTwoCamFlowSeqInputs):
    """08-1-sim two-camera inputs + passthrough of BOTH ``flow_scalar_seq`` (handled by the parent)
    and ``flow_field_seq`` (re-attached here, since the parent's rebuild would drop it)."""

    def __call__(self, data: dict) -> dict:
        field = data.get("flow_field_seq")
        inputs = super().__call__(data)                           # two cams + scalar passthrough
        if field is not None:
            inputs["flow_field_seq"] = np.asarray(field, dtype=np.float32)
        return inputs


@dataclasses.dataclass(frozen=True)
class AppendFieldSeqToState(_transforms.DataTransformFn):
    """LAST model transform (AFTER ``AppendFlowScalarSeqToState``): state <- concat([state, field]).
    Runs after the scalar append, so the tail order is [proprio_8, scalar_2N, field_{n_tac*252}] --
    exactly what ``Pi0TacPCAE10_1SimSeq._flow_field_sequence`` expects."""

    def __call__(self, data: dict) -> dict:
        field = data.pop("flow_field_seq", None)
        if field is not None:
            state = np.asarray(data["state"], dtype=np.float32)
            data["state"] = np.concatenate([state, np.asarray(field, dtype=np.float32)], axis=-1)
        return data


@dataclasses.dataclass(frozen=True)
class SimFieldSeqModelTransformFactory:
    """pi05 model transforms + BOTH state-tail appends (scalar then field). ResizeImages does NOT
    touch the field (it rides the state tail, not an image key)."""

    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        return _transforms.Group(
            inputs=[
                _transforms.InjectDefaultPrompt(self.default_prompt),
                _transforms.ResizeImages(224, 224),
                _transforms.TokenizePrompt(
                    _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                    discrete_state_input=getattr(model_config, "discrete_state_input", False),
                ),
                _transforms.PadStatesAndActions(model_config.action_dim),
                cfg08.AppendFlowScalarSeqToState(),     # tail += scalar_2N  (for stage p)
                AppendFieldSeqToState(),                # tail += field_{n_tac*252}  (for fast)
            ],
        )


@dataclasses.dataclass(frozen=True)
class LeRobotUnivtacSim10_1SeqDataConfig(_config.DataConfigFactory):
    use_delta_actions: bool = True
    default_prompt: str | None = INSERT_TUBE_PROMPT
    marker_seq_dir: str = MARKER_SEQ_DIR
    field_dir: str = MARKER_FIELD_DIR
    action_horizon: int = ACTION_HORIZON
    n_tac: int = N_TAC
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        repack = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {
                            "cam_high": "observation.images.cam_high",
                            "cam_left_wrist": "observation.images.cam_left_wrist",
                        },
                        "state": "observation.state",
                        "actions": "action",
                        "episode_index": "episode_index",
                        "frame_index": "frame_index",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            # FieldSeqInject PEEKS episode/frame; MarkerScalarSeqInject (reused) then POPS them.
            inputs=[
                FieldSeqInject(self.field_dir, self.n_tac),
                cfg08.MarkerScalarSeqInject(self.marker_seq_dir, self.action_horizon),
                SimTwoCamFieldSeqInputs(),
            ],
            outputs=[ur7e_policy.UR7EOutputs(action_dim=UNIVTAC_SIM_ACTION_DIM)],
        )
        if self.use_delta_actions:
            delta_mask = _transforms.make_bool_mask(UNIVTAC_SIM_ACTION_DIM - 1, -1)   # 7 rel, grip abs
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_mask)],
                outputs=[_transforms.AbsoluteActions(delta_mask)],
            )
        model_transforms = SimFieldSeqModelTransformFactory(default_prompt=self.default_prompt)(model_config)
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


def make_config(num_train_steps: int = 30_000, batch_size: int = 64) -> _config.TrainConfig:
    return _config.TrainConfig(
        name=CONFIG_NAME,
        exp_name=CONFIG_NAME,
        wandb_enabled=False,
        model=Pi0TacPCAE10_1SimSeqConfig(
            pi05=True,
            action_dim=UNIVTAC_SIM_ACTION_DIM,
            action_horizon=ACTION_HORIZON,
            siglip_variant="So400m/14",
            tactile_stack_mode="gray",
            tactile_patch_size=32,
            diff_hidden_width=64,
            film_hidden_width=None,
            tactile_diff_scale=cfg08._TACTILE_DIFF_SCALE,
            num_tactile_experts=4,
            tactile_route_temperature=2.0,
            tactile_route_logit_clip=6.0,
            gate_k_init=cfg08._GATE_K_INIT,
            gate_tau_init=cfg08._GATE_TAU_INIT,
            n_tac=N_TAC,
            flow_hw=FLOW_HW,
        ),
        data=LeRobotUnivtacSim10_1SeqDataConfig(
            repo_id=REPO_ID,
            assets=_config.AssetsConfig(
                # REUSE the 08-1-sim norm stats (identical 8-D state + delta-actions; both tails are
                # appended after Normalize, so they never enter norm stats).
                assets_dir=f"{OPENPI_ROOT}/assets/univtac_insert_tube_08_1_sim",
                asset_id=REPO_ID,
            ),
            default_prompt=INSERT_TUBE_PROMPT,
            use_delta_actions=True,
        ),
        weight_loader=tac_pcae_weight_loaders.TacPCAECheckpointWeightLoader(PI05_BASE_PARAMS),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000, peak_lr=5e-5, decay_steps=num_train_steps, decay_lr=5e-5
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        num_train_steps=num_train_steps,
        batch_size=batch_size,
        fsdp_devices=4,
        num_workers=16,
        keep_period=None,
    )


def get_configs() -> list[_config.TrainConfig]:
    return [make_config()]

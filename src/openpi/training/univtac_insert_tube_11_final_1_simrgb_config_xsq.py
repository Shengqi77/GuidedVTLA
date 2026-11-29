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
import openpi.policies.ur7e_policy as ur7e_policy
import openpi.training.config as _config
import openpi.training.univtac_insert_tube_08_1_sim_config_xsq as cfg08
import openpi.training.univtac_insert_tube_10_1_sim_config_xsq as cfg10
import openpi.transforms as _transforms
from openpi.models.pi0_tac_11_final_1_simrgb_xsq import Pi0Tac11Final1SimRGBConfig

CONFIG_NAME = "univtac_insert_tube_11_final_1_simrgb"

REPO_ID = cfg10.REPO_ID
N_TAC = cfg10.N_TAC
TAC_HW = 128
M_LOW = 8
GUIDANCE_DIM = 64
STAGE_HIDDEN = 64
SIM_CUMU_NORM = 1.0
SIM_TRAN_NORM = 1.0

SIMTAC_SEQ_DIR = f"{cfg10.HF_LEROBOT_HOME}/{REPO_ID}/simtac_seq"


@functools.lru_cache(maxsize=256)
def _load_tac_seq(path: str) -> np.ndarray:
    return np.load(path)                       # [T, TAC_HW, TAC_HW, 3] uint8 gel image


@dataclasses.dataclass(frozen=True)
class TacRGBSeqInject(_transforms.DataTransformFn):
    """Attach the causal window of both gel streams as ``tac_l_0..`` / ``tac_r_0..`` image keys.

    PEEKS the indices (does NOT pop) -- ``MarkerScalarSeqInject`` runs after this and pops them.
    Window = frames ``[frame-(n_tac-1) .. frame]``, oldest->newest, front-padded by repeating frame
    0, matching the field window arm B uses so the two arms see the same temporal support.

    Stays uint8: ``ResizeImages`` is PIL-based and ``Observation.from_dict`` decodes back to
    [-1,1]. Missing sidecar -> no-op; the model then falls back to a zeros window, which its
    zero-init residual head turns into an exact identity.
    """

    tac_dir: str
    n_tac: int = N_TAC

    def __call__(self, data: dict) -> dict:
        if "episode_index" not in data or "frame_index" not in data:
            return data
        episode_index = int(np.asarray(data["episode_index"]).reshape(-1)[0])    # PEEK
        frame_index = int(np.asarray(data["frame_index"]).reshape(-1)[0])
        for side, tag in (("tac_left", "l"), ("tac_right", "r")):
            path = os.path.join(self.tac_dir, side, f"episode_{episode_index:06d}.npy")
            if not os.path.isfile(path):
                return data
            seq = _load_tac_seq(path)
            t_len = len(seq)
            fi = max(0, min(frame_index, t_len - 1))
            idx = [min(max(fi - (self.n_tac - 1) + j, 0), t_len - 1) for j in range(self.n_tac)]
            win = np.asarray(seq[idx], dtype=np.uint8)                # [n_tac, hw, hw, 3]
            for i in range(self.n_tac):
                data[f"tac_{tag}_{i}"] = win[i]
        return data


@dataclasses.dataclass(frozen=True)
class SimTwoCamTacRGBInputs(cfg08.SimTwoCamFlowSeqInputs):
    """Two-camera inputs + scalar passthrough (parent) + re-attach the ten RGB keys.

    The parent rebuilds ``images`` from scratch, so anything not explicitly carried across is lost.
    """

    n_tac: int = N_TAC

    def __call__(self, data: dict) -> dict:
        keys = [f"tac_{t}_{i}" for t in ("l", "r") for i in range(self.n_tac)]
        held = {k: data.pop(k) for k in keys if k in data}
        inputs = super().__call__(data)
        for k, v in held.items():
            inputs["image"][k] = np.asarray(v)          # uint8 for PIL-based ResizeImages
        return inputs


@dataclasses.dataclass(frozen=True)
class SimTacRGBModelTransformFactory(cfg10.SimFieldSeqModelTransformFactory):
    """Same as arm B's factory minus ``AppendFieldSeqToState`` -- arm A has no field tail.

    The scalar append stays: T_pro, and hence the routing weights and the gate, is defined on the
    marker scalars in both arms.
    """

    @override
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        group = super().__call__(model_config)
        kept = [t for t in group.inputs if not isinstance(t, cfg10.AppendFieldSeqToState)]
        return _transforms.Group(inputs=kept)


@dataclasses.dataclass(frozen=True)
class LeRobotUnivtacSim11Final1RGBDataConfig(_config.DataConfigFactory):
    use_delta_actions: bool = True
    default_prompt: str | None = cfg10.INSERT_TUBE_PROMPT
    marker_seq_dir: str = cfg10.MARKER_SEQ_DIR
    tac_dir: str = SIMTAC_SEQ_DIR
    action_horizon: int = cfg10.ACTION_HORIZON
    n_tac: int = N_TAC
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path,
               model_config: _model.BaseModelConfig) -> _config.DataConfig:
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
            # TacRGBSeqInject PEEKS episode/frame; MarkerScalarSeqInject then POPS them.
            inputs=[
                TacRGBSeqInject(self.tac_dir, self.n_tac),
                cfg08.MarkerScalarSeqInject(self.marker_seq_dir, self.action_horizon),
                SimTwoCamTacRGBInputs(n_tac=self.n_tac),
            ],
            outputs=[ur7e_policy.UR7EOutputs(action_dim=cfg10.UNIVTAC_SIM_ACTION_DIM)],
        )
        if self.use_delta_actions:
            delta_mask = _transforms.make_bool_mask(cfg10.UNIVTAC_SIM_ACTION_DIM - 1, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_mask)],
                outputs=[_transforms.AbsoluteActions(delta_mask)],
            )
        model_transforms = SimTacRGBModelTransformFactory(
            default_prompt=self.default_prompt)(model_config)
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


def make_config(num_train_steps: int = 30_000, batch_size: int = 64) -> _config.TrainConfig:
    base = cfg10.make_config(num_train_steps=num_train_steps, batch_size=batch_size)
    model = Pi0Tac11Final1SimRGBConfig(
        pi05=True,
        action_dim=cfg10.UNIVTAC_SIM_ACTION_DIM,
        action_horizon=cfg10.ACTION_HORIZON,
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
        guidance_dim=GUIDANCE_DIM,
        stage_hidden=STAGE_HIDDEN,
        cumu_norm=SIM_CUMU_NORM,
        tran_norm=SIM_TRAN_NORM,
        n_tac=N_TAC,
        tac_hw=TAC_HW,
        m_low=M_LOW,
    )
    data = LeRobotUnivtacSim11Final1RGBDataConfig(
        repo_id=REPO_ID,
        assets=_config.AssetsConfig(
            # Same reused 08-1-sim stats as arm B: the tails are appended after Normalize.
            assets_dir=f"{cfg10.OPENPI_ROOT}/assets/univtac_insert_tube_08_1_sim",
            asset_id=REPO_ID,
        ),
        default_prompt=cfg10.INSERT_TUBE_PROMPT,
        use_delta_actions=True,
    )
    return dataclasses.replace(base, name=CONFIG_NAME, exp_name=CONFIG_NAME,
                               model=model, data=data)


def get_configs() -> list[_config.TrainConfig]:
    return [make_config()]

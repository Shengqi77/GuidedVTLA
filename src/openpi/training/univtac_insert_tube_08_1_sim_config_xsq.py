"""GuidedVTLA simulation configuration and data transforms."""
from __future__ import annotations

import dataclasses
import functools
import os
import pathlib
from collections.abc import Sequence

import einops
import numpy as np
import tyro
from typing_extensions import override

import openpi.models.model as _model
import openpi.models.tokenizer as _tokenizer
import openpi.policies.ur7e_policy as ur7e_policy
import openpi.training.config as _config
import openpi.training.optimizer as _optimizer
import openpi.training.tac_pcae_weight_loaders as tac_pcae_weight_loaders
import openpi.transforms as _transforms
from openpi.models.pi0_tac_08_1_sim_seq_xsq import Pi0TacPCAE08_1SimSeqConfig

UNIVTAC_SIM_ACTION_DIM = 8            # [j1..j7, gripper]
ACTION_HORIZON = 50                   # predicted action chunk (fruits07 default). Model predicts 50;


CONFIG_NAME = "univtac_insert_tube_08_1_sim"
REPO_ID = "univtac_insert_tube_sim"
OPENPI_ROOT = os.environ.get("OPENPI_ROOT", os.environ.get("OPENPI_ROOT", str(__import__("pathlib").Path(__file__).resolve().parents[3])))


HF_LEROBOT_HOME = os.environ.get(
    "HF_LEROBOT_HOME", str(__import__("pathlib").Path.home()/".cache/huggingface/lerobot"))
assert os.environ.get("OPENPI_SERVE_WITHOUT_DATA") == "1" or os.path.isdir(HF_LEROBOT_HOME), (
    "HF_LEROBOT_HOME=%s does not exist; the sidecar injects would silently no-op and the "
    "fast expert would train on zeros" % HF_LEROBOT_HOME)     # where the sim LeRobot datasets live
MARKER_SEQ_DIR = f"{HF_LEROBOT_HOME}/{REPO_ID}/marker_scalar_seq"
PI05_BASE_PARAMS = __import__("os").environ.get("PI05_BASE_PARAMS", "gs://openpi-assets/checkpoints/pi05_base/params")
INSERT_TUBE_PROMPT = "Insert the tube into the holder"


_GATE_K_INIT = 60.0
_GATE_TAU_INIT = 0.08
_TACTILE_DIFF_SCALE = 1.0


@functools.lru_cache(maxsize=512)
def _load_marker_seq(path: str) -> np.ndarray:
    return np.load(path)


@dataclasses.dataclass(frozen=True)
class MarkerScalarSeqInject(_transforms.DataTransformFn):
    """Loads the per-episode [T,2] marker-scalar sidecar, SLICES the action-horizon window
    seq[frame:frame+N] (pad by repeating the last row past episode end), and attaches the flattened
    [2N] window as ``flow_scalar_seq`` (same key the model plumbing expects). Tolerant: absent
    episode/frame indices or a missing sidecar -> no-op (live serving falls back to the no-contact
    prior in the model)."""

    marker_seq_dir: str
    action_horizon: int = ACTION_HORIZON

    def __call__(self, data: dict) -> dict:
        if "episode_index" not in data or "frame_index" not in data:
            return data
        episode_index = int(np.asarray(data.pop("episode_index")).reshape(-1)[0])
        frame_index = int(np.asarray(data.pop("frame_index")).reshape(-1)[0])
        path = os.path.join(self.marker_seq_dir, f"episode_{episode_index:06d}.npy")
        if not os.path.isfile(path):
            return data
        seq = _load_marker_seq(path)                                   # [T,2]=[transient,cumulative]
        t_len = len(seq)
        n = self.action_horizon
        frame_index = max(0, min(frame_index, t_len - 1))
        window = seq[frame_index: frame_index + n]                     # [<=N, 2]
        if len(window) < n:
            pad = np.repeat(window[-1:], n - len(window), axis=0)
            window = np.concatenate([window, pad], axis=0)
        data["flow_scalar_seq"] = np.asarray(window, dtype=np.float32).reshape(-1)   # [2N]
        return data


def _parse_img(img) -> np.ndarray:
    """uint8/float CHW-or-HWC -> HWC uint8 (verbatim ur7e_policy._parse_ur7e_image logic)."""
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.floating):
        img = (255 * img).astype(np.uint8)
    if img.shape[0] == 3:
        img = einops.rearrange(img, "c h w -> h w c")
    return img


@dataclasses.dataclass(frozen=True)
class SimTwoCamFlowSeqInputs(_transforms.DataTransformFn):
    """TWO-camera pi0 inputs (base_0_rgb + left_wrist_0_rgb ONLY -- no invented third camera, no
    tactile image keys) + passthrough of ``flow_scalar_seq``.

    The model's embed_prefix iterates obs.images, so emitting only the two real cameras keeps the
    prefix minimal and, crucially, means NO tactile image is ever required (the sim model reads its
    tactile scalars from the state tail). The rebuild-from-scratch would drop flow_scalar_seq, so it
    is re-attached explicitly."""

    EXPECTED_CAMERAS: tuple[str, ...] = ("cam_high", "cam_left_wrist")

    def __call__(self, data: dict) -> dict:
        in_images = data["images"]
        unexpected = set(in_images) - set(self.EXPECTED_CAMERAS)
        if unexpected:
            raise ValueError(f"[08-1-sim] unexpected cameras {sorted(unexpected)}; expected {self.EXPECTED_CAMERAS}")
        if "cam_high" not in in_images:
            raise ValueError(f"[08-1-sim] cam_high required, got {tuple(in_images)}")

        images = {"base_0_rgb": _parse_img(in_images["cam_high"])}
        image_mask = {"base_0_rgb": np.True_}
        if "cam_left_wrist" in in_images:
            images["left_wrist_0_rgb"] = _parse_img(in_images["cam_left_wrist"])
            image_mask["left_wrist_0_rgb"] = np.True_

        # pi0.5 VLM requires 3 camera keys; sim has no right wrist -> zero image, masked out.
        images["right_wrist_0_rgb"] = np.zeros_like(images["base_0_rgb"])
        image_mask["right_wrist_0_rgb"] = np.False_

        inputs = {"image": images, "image_mask": image_mask, "state": np.asarray(data["state"])}
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        # passthrough: the rebuild would drop this key otherwise.
        if "flow_scalar_seq" in data:
            inputs["flow_scalar_seq"] = np.asarray(data["flow_scalar_seq"], dtype=np.float32)
        return inputs


@dataclasses.dataclass(frozen=True)
class AppendFlowScalarSeqToState(_transforms.DataTransformFn):
    """LAST model transform (AFTER Normalize): state <- concat([normalized 8-D state, flow_window]).
    The sim model reads it back off the tail; nothing else in the pi05 path consumes obs.state
    continuously."""

    def __call__(self, data: dict) -> dict:
        flow_scalar_seq = data.pop("flow_scalar_seq", None)
        if flow_scalar_seq is not None:
            state = np.asarray(data["state"], dtype=np.float32)
            data["state"] = np.concatenate([state, np.asarray(flow_scalar_seq, dtype=np.float32)], axis=-1)
        return data


@dataclasses.dataclass(frozen=True)
class SimFlowSeqModelTransformFactory:
    """pi0/pi05 model transforms + the flow_scalar_seq state-tail append (mirrors fruits07)."""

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
                AppendFlowScalarSeqToState(),
            ],
        )


@dataclasses.dataclass(frozen=True)
class LeRobotUnivtacSim08_1SeqDataConfig(_config.DataConfigFactory):
    use_delta_actions: bool = True
    default_prompt: str | None = INSERT_TUBE_PROMPT
    marker_seq_dir: str = MARKER_SEQ_DIR
    action_horizon: int = ACTION_HORIZON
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
            inputs=[MarkerScalarSeqInject(self.marker_seq_dir, self.action_horizon), SimTwoCamFlowSeqInputs()],
            outputs=[ur7e_policy.UR7EOutputs(action_dim=UNIVTAC_SIM_ACTION_DIM)],
        )
        if self.use_delta_actions:
            delta_mask = _transforms.make_bool_mask(UNIVTAC_SIM_ACTION_DIM - 1, -1)   # 7 rel, gripper abs
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_mask)],
                outputs=[_transforms.AbsoluteActions(delta_mask)],
            )
        model_transforms = SimFlowSeqModelTransformFactory(default_prompt=self.default_prompt)(model_config)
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
        model=Pi0TacPCAE08_1SimSeqConfig(
            pi05=True,
            action_dim=UNIVTAC_SIM_ACTION_DIM,
            action_horizon=ACTION_HORIZON,
            siglip_variant="So400m/14",
            tactile_stack_mode="gray",
            tactile_patch_size=32,
            diff_hidden_width=64,
            film_hidden_width=None,
            tactile_diff_scale=_TACTILE_DIFF_SCALE,
            num_tactile_experts=4,
            tactile_route_temperature=2.0,
            tactile_route_logit_clip=6.0,
            gate_k_init=_GATE_K_INIT,
            gate_tau_init=_GATE_TAU_INIT,
        ),
        data=LeRobotUnivtacSim08_1SeqDataConfig(
            repo_id=REPO_ID,
            assets=_config.AssetsConfig(


                assets_dir=f"{OPENPI_ROOT}/assets/{CONFIG_NAME}",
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

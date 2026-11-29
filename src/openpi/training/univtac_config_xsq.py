import dataclasses
import pathlib
from collections.abc import Sequence

import tyro
from typing_extensions import override

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.tokenizer as _tokenizer
import openpi.policies.univtac_policy_xsq as univtac_policy_xsq
import openpi.training.config as _config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms


DEFAULT_INSERT_HDMI_PROMPT = "Insert the HDMI plug into the port"
DEFAULT_INSERT_TUBE_PROMPT = "Insert the tube into the hole"
DEFAULT_PI05_PARAMS_PATH = __import__("os").environ.get("PI05_BASE_PARAMS", "gs://openpi-assets/checkpoints/pi05_base/params")
DEFAULT_PI05_TORCH_PATH = __import__("os").environ.get("PI05_TORCH_PATH", "./pretrained/pi05_base")
DEFAULT_PI05_BASE_ASSETS_DIR = __import__("os").environ.get("PI05_BASE_ASSETS", "./pretrained/pi05_base/assets")


@dataclasses.dataclass(frozen=True)
class UniVTACModelTransformFactoryXSQ:
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0 | _model.ModelType.PI05:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                            discrete_state_input=getattr(model_config, "discrete_state_input", False),
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _:
                raise ValueError(f"Unsupported model type for UniVTAC config: {model_config.model_type}")


@dataclasses.dataclass(frozen=True)
class LeRobotUniVTACDataConfigXSQ(_config.DataConfigFactory):
    # UniVTAC uses 8D qpos: 7 Franka joints + gripper. When enabled, the first
    # 7 arm joints become deltas and the gripper remains absolute.
    use_delta_joint_actions: bool = True
    default_prompt: str | None = DEFAULT_INSERT_HDMI_PROMPT
    repack_transforms_univtac: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {
                            "cam_high": "observation.images.cam_high",
                        },
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )
    )
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        data_transforms = _transforms.Group(
            inputs=[univtac_policy_xsq.UniVTACInputsXSQ()],
            outputs=[univtac_policy_xsq.UniVTACOutputsXSQ(action_dim=8)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = UniVTACModelTransformFactoryXSQ(default_prompt=self.default_prompt)(model_config)
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms_univtac,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


def make_univtac_insert_hdmi_config_xsq(
    *,
    name: str,
    repo_id: str = "univtac_insert_hdmi_xsq",
    default_prompt: str = DEFAULT_INSERT_HDMI_PROMPT,
    assets: _config.AssetsConfig | None = None,
    num_train_steps: int = 20_000,
    batch_size: int = 32,
    use_delta_joint_actions: bool = True,
) -> _config.TrainConfig:
    return _config.TrainConfig(
        name=name,
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotUniVTACDataConfigXSQ(
            repo_id=repo_id,
            assets=assets or _config.AssetsConfig(),
            default_prompt=default_prompt,
            use_delta_joint_actions=use_delta_joint_actions,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(DEFAULT_PI05_PARAMS_PATH),
        pytorch_weight_path=DEFAULT_PI05_TORCH_PATH,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=20_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        num_train_steps=num_train_steps,
        batch_size=batch_size,
    )


# Other six UniVTAC sim tasks (besides insert_HDMI / insert_tube), vision-only
# delta configs. repo_id -> training/inference prompt.
UNIVTAC_VONLY_TASKS_XSQ = {
    "univtac_grasp_classify_xsq": "Grasp the object",
    "univtac_insert_hole_xsq": "Insert the peg into the hole",
    "univtac_lift_bottle_xsq": "Lift the bottle",
    "univtac_lift_can_xsq": "Lift the can",
    "univtac_pull_out_key_xsq": "Pull out the key",
    "univtac_put_bottle_in_shelf_xsq": "Put the bottle in the shelf",
}


def _make_univtac_vonly_task_configs() -> list[_config.TrainConfig]:
    configs: list[_config.TrainConfig] = []
    for repo_id, prompt in UNIVTAC_VONLY_TASKS_XSQ.items():
        configs.append(
            make_univtac_insert_hdmi_config_xsq(
                name=f"{repo_id}_stats",
                repo_id=repo_id,
                default_prompt=prompt,
            )
        )
        configs.append(
            make_univtac_insert_hdmi_config_xsq(
                name=f"{repo_id}_train",
                repo_id=repo_id,
                default_prompt=prompt,
                assets=_config.AssetsConfig(
                    assets_dir=f"assets/{repo_id}_stats",
                    asset_id=repo_id,
                ),
            )
        )
    return configs


def get_univtac_configs_xsq() -> list[_config.TrainConfig]:
    repo_id = "univtac_insert_hdmi_xsq"
    return [
        make_univtac_insert_hdmi_config_xsq(
            name="univtac_insert_hdmi_xsq_stats",
            repo_id=repo_id,
        ),
        make_univtac_insert_hdmi_config_xsq(
            name="univtac_insert_hdmi_xsq_train",
            repo_id=repo_id,
            assets=_config.AssetsConfig(
                assets_dir="assets/univtac_insert_hdmi_xsq_stats",
                asset_id=repo_id,
            ),
        ),
        make_univtac_insert_hdmi_config_xsq(
            name="univtac_insert_hdmi_xsq_stats_abs",
            repo_id=repo_id,
            use_delta_joint_actions=False,
        ),
        make_univtac_insert_hdmi_config_xsq(
            name="univtac_insert_hdmi_xsq_train_abs",
            repo_id=repo_id,
            assets=_config.AssetsConfig(
                assets_dir="assets/univtac_insert_hdmi_xsq_stats_abs",
                asset_id=repo_id,
            ),
            use_delta_joint_actions=False,
        ),
        make_univtac_insert_hdmi_config_xsq(
            name="univtac_insert_hdmi_xsq_pi05_base_franka_abs",
            repo_id=repo_id,
            assets=_config.AssetsConfig(
                assets_dir=DEFAULT_PI05_BASE_ASSETS_DIR,
                asset_id="franka",
            ),
            use_delta_joint_actions=False,
        ),
        # --- insert_tube (vision-only, delta arm + absolute gripper) ---
        make_univtac_insert_hdmi_config_xsq(
            name="univtac_insert_tube_xsq_stats",
            repo_id="univtac_insert_tube_xsq",
            default_prompt=DEFAULT_INSERT_TUBE_PROMPT,
        ),
        make_univtac_insert_hdmi_config_xsq(
            name="univtac_insert_tube_xsq_train",
            repo_id="univtac_insert_tube_xsq",
            default_prompt=DEFAULT_INSERT_TUBE_PROMPT,
            assets=_config.AssetsConfig(
                assets_dir="assets/univtac_insert_tube_xsq_stats",
                asset_id="univtac_insert_tube_xsq",
            ),
        ),
        *_make_univtac_vonly_task_configs(),
    ]

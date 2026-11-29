import dataclasses
import pathlib
from collections.abc import Sequence

import tyro
from typing_extensions import override

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.tokenizer as _tokenizer
import openpi.policies.ur7e_policy as ur7e_policy
import openpi.training.config as _config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms


@dataclasses.dataclass(frozen=True)
class UR7EModelTransformFactory:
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
                raise ValueError(f"Unsupported model type for UR7E config: {model_config.model_type}")


@dataclasses.dataclass(frozen=True)
class LeRobotUR7EDataConfig(_config.DataConfigFactory):
    # UR7E action/state layout is 6 arm joints + 1 gripper.
    # When enabled, the first 6 joint actions become deltas and the gripper remains absolute.
    use_delta_joint_actions: bool = True
    default_prompt: str | None = None
    repack_transforms_ur7e: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {
                            "cam_high": "observation.images.cam_high",
                            "cam_left_wrist": "observation.images.cam_left_wrist",
                            "cam_right_wrist": "observation.images.cam_right_wrist",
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
            inputs=[ur7e_policy.UR7EInputs()],
            outputs=[ur7e_policy.UR7EOutputs(action_dim=7)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask_ur7e = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask_ur7e)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask_ur7e)],
            )

        model_transforms = UR7EModelTransformFactory(default_prompt=self.default_prompt)(model_config)
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms_ur7e,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


def make_ur7e_config(
    *,
    name: str,
    repo_id: str,
    default_prompt: str,
    params_path: str = __import__("os").environ.get("PI05_BASE_PARAMS", "gs://openpi-assets/checkpoints/pi05_base/params"),
    pytorch_weight_path: str = __import__("os").environ.get("PI05_TORCH_PATH", "./pretrained/pi05_base"),
    num_train_steps: int = 20_000,
    batch_size: int = 32,
    use_delta_joint_actions: bool = True,
) -> _config.TrainConfig:
    return _config.TrainConfig(
        name=name,
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotUR7EDataConfig(
            repo_id=repo_id,
            assets=_config.AssetsConfig(),
            default_prompt=default_prompt,
            use_delta_joint_actions=use_delta_joint_actions,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(params_path),
        pytorch_weight_path=pytorch_weight_path,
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


def make_ur7e_0517_test_pick_cube_config() -> _config.TrainConfig:
    return make_ur7e_config(
        name="ur7e_0517_test_pick_cube",
        repo_id="UR7E_0517_test_pick_cube",
        default_prompt="Pick the green box and place into the plate",
    )


def get_ur7e_configs() -> list[_config.TrainConfig]:
    return [
        make_ur7e_0517_test_pick_cube_config(),
        make_ur7e_config(
    name="ur7e_0518_test_pick_cube",
    repo_id="UR7E_0518_test_pick_cube",
    default_prompt="Pick the green box and place into the plate",
),
        make_ur7e_config(
    name="UR7E_0518_test_pick_cube_correct_gripper",
    repo_id="UR7E_0518_test_pick_cube_correct_gripper",
    default_prompt="Pick the green box and place into the plate",
),
    ]

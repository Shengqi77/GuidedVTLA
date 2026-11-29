import dataclasses
from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import gemma_tactile_moe as _gemma
from openpi.models import model as _model
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0_tac_pcae import Pi0TacPCAE


@dataclasses.dataclass(frozen=True)
class Pi0TacPCAEConfig(_model.BaseModelConfig):
    """PI0/PI05 config for the tac_pcae fused route.

    The suffix is intentionally distinct from the previous TacDiff and
    correction_action_expert routes.
    """

    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"
    siglip_variant: str = "So400m/14"

    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    pi05: bool = True
    discrete_state_input: bool = None  # type: ignore

    tactile_patch_size: int = 32
    tactile_stack_mode: str = "gray"
    diff_hidden_width: int = 64
    film_hidden_width: int | None = None
    tactile_diff_scale: float = 1.0
    num_tactile_experts: int = 4
    tactile_route_temperature: float = 2.0
    tactile_route_logit_clip: float = 6.0

    def __post_init__(self):
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
        if self.tactile_patch_size < 1:
            raise ValueError("tactile_patch_size must be >= 1")
        if self.tactile_stack_mode not in {"gray", "rgb"}:
            raise ValueError("tactile_stack_mode must be 'gray' or 'rgb'")
        if self.diff_hidden_width < 1:
            raise ValueError("diff_hidden_width must be >= 1")
        if self.film_hidden_width is not None and self.film_hidden_width < 1:
            raise ValueError("film_hidden_width must be >= 1")
        if self.tactile_diff_scale <= 0:
            raise ValueError("tactile_diff_scale must be > 0")
        if self.num_tactile_experts < 1:
            raise ValueError("num_tactile_experts must be >= 1")
        if self.tactile_route_temperature <= 0:
            raise ValueError("tactile_route_temperature must be > 0")

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0TacPCAE":
        from openpi.models.pi0_tac_pcae import Pi0TacPCAE

        return Pi0TacPCAE(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                    "tactile_current": image_spec,
                    "tactile_prev": image_spec,
                    "tactile_initial": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(gemma_params_filter)
            if "lora" not in self.action_expert_variant:
                filters.append(nnx.Not(action_expert_params_filter))
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(action_expert_params_filter)
            has_lora = True

        if has_lora:
            filters.append(nnx.Not(nnx_utils.PathRegex(".*lora.*")))
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)

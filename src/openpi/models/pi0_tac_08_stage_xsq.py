"""08 GuidedVTLA -- SLOW expert with an explicit contact-stage posterior (shared guidance)."""
from __future__ import annotations

import dataclasses

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

import openpi.models.model as _model
from openpi.models.pi0_tac_pcae_flexiv_monotac_flow_config_xsq import (
    Pi0TacPCAEFlexivMonoTacFlowNoVisFilmConfig,
)
from openpi.models.pi0_tac_pcae_flexiv_monotac_flow_xsq import Pi0TacPCAEFlexivMonoTacFlowNoVisFilm
from openpi.shared import array_typing as at


@dataclasses.dataclass(frozen=True)
class Pi0TacPCAE08StageConfig(Pi0TacPCAEFlexivMonoTacFlowNoVisFilmConfig):
    """K stages = num_tactile_experts. Stage head hidden width and softmax temperature."""

    stage_hidden: int = 64
    stage_temperature: float = 1.0

    @override
    def create(self, rng: at.KeyArrayLike):
        return Pi0TacPCAE08Stage(self, rngs=nnx.Rngs(rng))


class Pi0TacPCAE08Stage(Pi0TacPCAEFlexivMonoTacFlowNoVisFilm):
    def __init__(self, config: Pi0TacPCAE08StageConfig, rngs: nnx.Rngs):
        super().__init__(config, rngs=rngs)
        k = self.num_tactile_experts  # stage count == expert count
        self.stage_in = nnx.Linear(2, config.stage_hidden, rngs=rngs)
        self.stage_out = nnx.Linear(config.stage_hidden, k, rngs=rngs)
        self._stage_temp = float(config.stage_temperature)

    # ---- shared stage guidance e^D = p (K-way contact-stage posterior) ------------------
    def compute_stage_posterior(self, obs: _model.Observation):
        """-> [b, K] softmax over contact stages, from the transient/cumulative flow scalars."""
        current, prev, initial = self._get_tactile_images(obs)
        _, (frame_diff_gray, accum_diff_gray) = self._build_tactile_stack(current, prev, initial)
        tran = self._flow_grid_scalar(frame_diff_gray)   # [b] transient
        cumu = self._flow_grid_scalar(accum_diff_gray)   # [b] cumulative
        feat = jnp.stack([jnp.clip(tran, 0.0, 1.0), jnp.clip(cumu, 0.0, 1.0)], axis=-1)  # [b,2]
        h = nnx.swish(self.stage_in(feat))
        logits = self.stage_out(h)
        logits = jnp.clip(logits, -self.tactile_route_logit_clip, self.tactile_route_logit_clip)
        return jax.nn.softmax(logits / self._stage_temp, axis=-1)  # [b, K]

    # ---- MoE route weights = stage posterior (stage k <-> expert k) ----------------------
    @override
    def compute_tactile_route_weights(self, obs: _model.Observation):
        p = self.compute_stage_posterior(obs)
        route_len = self.action_horizon if self.pi05 else self.action_horizon + 1
        return einops.repeat(p, "b e -> b t e", t=route_len)

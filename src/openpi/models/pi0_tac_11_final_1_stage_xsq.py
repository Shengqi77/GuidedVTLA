"""11_final_1 GuidedVTLA -- SLOW expert stage head with an explicit SHARED GUIDANCE vector."""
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
class Pi0Tac11Final1StageConfig(Pi0TacPCAEFlexivMonoTacFlowNoVisFilmConfig):
    """K stages = num_tactile_experts."""

    guidance_dim: int = 64          # d, width of the shared guidance T_pro
    stage_hidden: int = 64          # width of each per-channel branch (E_cumu / E_tran)
    stage_temperature: float = 1.0

    # per-channel p99 of the RAW grid-sum. MUST be recalibrated per task.
    cumu_norm: float = 2.0
    tran_norm: float = 2.0

    @override
    def create(self, rng: at.KeyArrayLike):
        return Pi0Tac11Final1Stage(self, rngs=nnx.Rngs(rng))


class Pi0Tac11Final1Stage(Pi0TacPCAEFlexivMonoTacFlowNoVisFilm):
    def __init__(self, config: Pi0Tac11Final1StageConfig, rngs: nnx.Rngs):
        super().__init__(config, rngs=rngs)
        k = max(1, self.num_tactile_experts)   # 0 = xiaorong2; see pi0_tac_pcae.py
        d = int(config.guidance_dim)
        h = int(config.stage_hidden)

        # two independent motion-encoder branches, one per tactile channel
        self.enc_tran = nnx.Linear(1, h, rngs=rngs)
        self.enc_cumu = nnx.Linear(1, h, rngs=rngs)
        # fusion -> the shared guidance T_pro
        self.fuse = nnx.Linear(2 * h, d, rngs=rngs)
        # router: guidance -> stage logits
        self.route = nnx.Linear(d, k, rngs=rngs)

        self.guidance_dim = d
        self._stage_temp = float(config.stage_temperature)
        self._cumu_norm = float(config.cumu_norm)
        self._tran_norm = float(config.tran_norm)

    # ---- raw tactile scalars (also used by the offline correspondence diagnostic) --------
    def compute_tactile_scalars(self, obs: _model.Observation):
        """-> (tran, cumu), each [b], normalised per channel and clipped to [0,1]."""
        current, prev, initial = self._get_tactile_images(obs)
        _, (frame_diff_gray, accum_diff_gray) = self._build_tactile_stack(current, prev, initial)
        # the base divides by flow_norm; undo it so each channel can use its own p99
        raw_tran = self._flow_grid_scalar(frame_diff_gray) * self._flow_norm
        raw_cumu = self._flow_grid_scalar(accum_diff_gray) * self._flow_norm
        tran = jnp.clip(raw_tran / self._tran_norm, 0.0, 1.0)
        cumu = jnp.clip(raw_cumu / self._cumu_norm, 0.0, 1.0)
        return tran, cumu

    # ---- the SHARED proactive guidance T_pro (pre-softmax, continuous in the scalars) ----
    def compute_shared_guidance(self, obs: _model.Observation):
        """-> [b, d]. Consumed by the MoE router here and by the fast expert."""
        tran, cumu = self.compute_tactile_scalars(obs)
        z_tran = nnx.swish(self.enc_tran(tran[:, None]))     # [b, h]
        z_cumu = nnx.swish(self.enc_cumu(cumu[:, None]))     # [b, h]
        return self.fuse(jnp.concatenate([z_tran, z_cumu], axis=-1))  # [b, d]

    # ---- K-way stage posterior, from the guidance ---------------------------------------
    def compute_stage_posterior(self, obs: _model.Observation):
        """-> [b, K] softmax over contact stages."""
        t_pro = self.compute_shared_guidance(obs)
        logits = self.route(t_pro)
        logits = jnp.clip(logits, -self.tactile_route_logit_clip, self.tactile_route_logit_clip)
        return jax.nn.softmax(logits / self._stage_temp, axis=-1)     # [b, K]

    # ---- MoE route weights = stage posterior (stage k <-> expert k) ----------------------
    @override
    def compute_tactile_route_weights(self, obs: _model.Observation):
        p = self.compute_stage_posterior(obs)
        route_len = self.action_horizon if self.pi05 else self.action_horizon + 1
        return einops.repeat(p, "b e -> b t e", t=route_len)

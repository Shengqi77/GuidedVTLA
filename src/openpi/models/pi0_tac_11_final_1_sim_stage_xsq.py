"""11_final_1 SIM slow head -- the shared guidance read from the STATE TAIL."""
from __future__ import annotations

import dataclasses

import flax.nnx as nnx
import jax.numpy as jnp
from typing_extensions import override

import openpi.models.model as _model
from openpi.models.pi0_tac_11_final_1_stage_xsq import Pi0Tac11Final1Stage
from openpi.models.pi0_tac_11_final_1_stage_xsq import Pi0Tac11Final1StageConfig
from openpi.shared import array_typing as at


@dataclasses.dataclass(frozen=True)
class Pi0Tac11Final1SimStageConfig(Pi0Tac11Final1StageConfig):
    """Sim variant. The sidecar already normalises, so both norms default to 1.0."""

    cumu_norm: float = 1.0
    tran_norm: float = 1.0

    @override
    def create(self, rng: at.KeyArrayLike):
        return Pi0Tac11Final1SimStage(self, rngs=nnx.Rngs(rng))


class Pi0Tac11Final1SimStage(Pi0Tac11Final1Stage):
    """Slow head whose tactile scalars come from the state tail rather than from images."""

    @override
    def compute_tactile_scalars(self, obs: _model.Observation):
        """-> (tran, cumu), each [b], clipped to [0,1].

        Row 0 of the state-tail window is the current frame. If the tail is absent (deploy with no
        sidecar) we return the no-contact prior of zeros, so the stage head still yields a finite
        posterior instead of crashing -- the same fallback the 08-sim head uses.
        """
        state = obs.state
        if state.shape[-1] >= self.action_dim + 2:
            feat = state[..., self.action_dim: self.action_dim + 2].astype(jnp.float32)
            tran = jnp.clip(feat[..., 0] / self._tran_norm, 0.0, 1.0)
            cumu = jnp.clip(feat[..., 1] / self._cumu_norm, 0.0, 1.0)
            return tran, cumu
        z = jnp.zeros(state.shape[:-1], dtype=jnp.float32)
        return z, z

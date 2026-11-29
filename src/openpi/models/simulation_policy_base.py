"""08-1-SIM-seq GuidedVTLA -- SLOW + FAST joint model for UniVTAC *simulation* GelSight."""
from __future__ import annotations

import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

import openpi.models.model as _model
from openpi.models.slow_fast_policy_base import Pi0TacPCAE08_1, Pi0TacPCAE08_1Config
from openpi.shared import array_typing as at


@dataclasses.dataclass(frozen=True)
class Pi0TacPCAE08_1SimSeqConfig(Pi0TacPCAE08_1Config):
    """08-1-sim-seq = 08-1, but BOTH tactile scalar reads come from the state tail
    (state = [state_8, flow_window_{N*2}]); no tactile image path is ever invoked."""

    @override
    def create(self, rng: at.KeyArrayLike):
        return Pi0TacPCAE08_1SimSeq(self, rngs=nnx.Rngs(rng))


class Pi0TacPCAE08_1SimSeq(Pi0TacPCAE08_1):
    def __init__(self, config: Pi0TacPCAE08_1SimSeqConfig, rngs: nnx.Rngs):
        super().__init__(config, rngs=rngs)

    def _current_flow_feature(self, obs: _model.Observation):
        """-> [b, 2] current-frame [transient, cumulative], clipped to [0,1], from the state tail.

        The tail window (see the sim config) is ``state[..., action_dim:action_dim+2N]`` laid out as
        [seq[frame], seq[frame+1], ...]; row 0 is the CURRENT frame, so the current-frame feature is
        the first pair ``state[..., action_dim:action_dim+2]``. If the tail is absent (state is
        exactly ``action_dim``-wide, e.g. deploy without a sidecar) we return the NO-CONTACT prior
        (zeros) so the stage head produces a fixed, finite posterior instead of crashing."""
        state = obs.state
        if state.shape[-1] >= self.action_dim + 2:
            feat = state[..., self.action_dim: self.action_dim + 2]        # [b, 2]
            return jnp.clip(feat.astype(jnp.float32), 0.0, 1.0)
        return jnp.zeros((*state.shape[:-1], 2), dtype=jnp.float32)

    @override
    def compute_stage_posterior(self, obs: _model.Observation):
        """-> [b, K] softmax over contact stages, from the state-tail [transient, cumulative].

        Same learned head/temperature/clip as Pi0TacPCAE08Stage.compute_stage_posterior, but the 2
        input scalars come from the state tail instead of ``_flow_grid_scalar`` over tactile images
        (sim carries no tactile images)."""
        feat = self._current_flow_feature(obs)                            # [b, 2] already clipped
        h = nnx.swish(self.stage_in(feat))
        logits = self.stage_out(h)
        logits = jnp.clip(logits, -self.tactile_route_logit_clip, self.tactile_route_logit_clip)
        return jax.nn.softmax(logits / self._stage_temp, axis=-1)         # [b, K]

    @override
    def _tactile_flow_sequence(self, obs: _model.Observation):
        """-> [b, N, 2] per-step [transient, cumulative] from the state tail (clipped [0,1]).

        Identical to Pi0TacPCAE08_1Seq: recover ``state[..., action_dim:action_dim+2N]`` -> [b,N,2].
        If the tail is absent, broadcast the (zero) current feature over N so the fast GRU still
        receives a well-shaped, finite sequence (no tactile-image fallback in sim)."""
        n = self.action_horizon
        tail_end = self.action_dim + 2 * n
        state = obs.state
        if state.shape[-1] >= tail_end:
            window = state[..., self.action_dim:tail_end]                 # [b, 2N]
            seq = window.reshape(*window.shape[:-1], n, 2)                # [b, N, 2]
            return jnp.clip(seq.astype(jnp.float32), 0.0, 1.0)
        feat = self._current_flow_feature(obs)                            # [b, 2]
        return jnp.broadcast_to(feat[..., None, :], (*feat.shape[:-1], n, 2))

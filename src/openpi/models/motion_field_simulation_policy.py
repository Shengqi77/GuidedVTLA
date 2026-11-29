"""10-1-SIM-seq GuidedVTLA -- SLOW + FAST joint model for UniVTAC *simulation* GelSight."""
from __future__ import annotations

import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

import openpi.models.model as _model
from openpi.models.motion_field_policy import Pi0TacPCAE10_1, Pi0TacPCAE10_1Config
from openpi.shared import array_typing as at


_FIELD_ROWS = 7
_FIELD_COLS = 18          # 2 * 9 (left | right)
_FIELD_CH = 2
_FIELD_LEN_PER_FRAME = _FIELD_ROWS * _FIELD_COLS * _FIELD_CH   # 252


@dataclasses.dataclass(frozen=True)
class Pi0TacPCAE10_1SimSeqConfig(Pi0TacPCAE10_1Config):
    """10-1-sim-seq = 10-1, but the direction-aware fast corrector reads a CAUSAL marker
    DISPLACEMENT-FIELD window from the state tail, and the stage posterior p reads the scalar
    [transient, cumulative] from the state tail (both sim state-tail reads; no tactile-image path is
    ever invoked)."""

    @override
    def create(self, rng: at.KeyArrayLike):
        return Pi0TacPCAE10_1SimSeq(self, rngs=nnx.Rngs(rng))


class Pi0TacPCAE10_1SimSeq(Pi0TacPCAE10_1):
    def __init__(self, config: Pi0TacPCAE10_1SimSeqConfig, rngs: nnx.Rngs):
        super().__init__(config, rngs=rngs)

    # ---- stage posterior p from the state-tail scalar (方案B, UNCHANGED from 08-1-sim) -----
    def _current_flow_feature(self, obs: _model.Observation):
        """-> [b, 2] current-frame [transient, cumulative], clipped [0,1], from the state tail.

        The scalar window (see the sim config) is ``state[action_dim:action_dim+2N]`` laid out as
        [seq[frame], seq[frame+1], ...]; row 0 (the first pair) is the CURRENT frame. If the tail is
        absent, return the NO-CONTACT prior (zeros)."""
        state = obs.state
        if state.shape[-1] >= self.action_dim + 2:
            feat = state[..., self.action_dim: self.action_dim + 2]
            return jnp.clip(feat.astype(jnp.float32), 0.0, 1.0)
        return jnp.zeros((*state.shape[:-1], 2), dtype=jnp.float32)

    @override
    def compute_stage_posterior(self, obs: _model.Observation):
        """-> [b, K] softmax over contact stages, from the state-tail [transient, cumulative].

        Same learned head/temperature/clip as Pi0TacPCAE08Stage.compute_stage_posterior, but the 2
        input scalars come from the state tail (sim carries no tactile images)."""
        feat = self._current_flow_feature(obs)                            # [b, 2] clipped
        h = nnx.swish(self.stage_in(feat))
        logits = self.stage_out(h)
        logits = jnp.clip(logits, -self.tactile_route_logit_clip, self.tactile_route_logit_clip)
        return jax.nn.softmax(logits / self._stage_temp, axis=-1)         # [b, K]


    @override
    def _flow_field_sequence(self, obs: _model.Observation):
        """-> [b, n_tac, flow_hw, flow_hw, 2] causal marker DISPLACEMENT-FIELD window.

        Recovers the flattened field window from the state tail immediately AFTER the 2N scalar
        window: ``state[action_dim+2N : action_dim+2N + n_tac*252]``, reshapes to
        ``[b, n_tac, 7, 18, 2]`` (oldest->newest; the config front-pads short causal windows) and
        spatially resizes 7x18 -> flow_hw x flow_hw (linear) so the corrector's ResNet sees the same
        interface as the real 10-1's optical-flow field. Channels 0,1 = (u,v) displacement; NOT
        re-scaled (signed 方案B floats; the ResNet first conv / GroupNorm absorb scaling). If the
        field tail is absent (deploy / no sidecar) -> inherited ZEROS window (exact no-op at init)."""
        n = self.action_horizon
        field_start = self.action_dim + 2 * n
        field_len = self.n_tac * _FIELD_LEN_PER_FRAME
        state = obs.state
        if state.shape[-1] < field_start + field_len:
            # No field modality present -> inherited zeros fallback (exact no-op at init).
            return super()._flow_field_sequence(obs)

        b = state.shape[0]
        flat = state[..., field_start: field_start + field_len].astype(jnp.float32)   # [b, n_tac*252]
        field = flat.reshape(b, self.n_tac, _FIELD_ROWS, _FIELD_COLS, _FIELD_CH)       # [b,nt,7,18,2]
        if (_FIELD_ROWS != self.flow_hw) or (_FIELD_COLS != self.flow_hw):
            field = jax.image.resize(
                field, (b, self.n_tac, self.flow_hw, self.flow_hw, _FIELD_CH), method="linear"
            )
        return field                                                                   # (u,v) field

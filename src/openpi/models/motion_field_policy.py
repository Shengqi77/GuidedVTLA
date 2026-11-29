"""10-1 GuidedVTLA -- SLOW + FAST joint model with a DIRECTION-AWARE reactive fast expert."""
from __future__ import annotations

import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

import openpi.models.model as _model
from openpi.models.contact_routing_policy import Pi0TacPCAE08Stage
from openpi.models.state_conditioned_policy import Pi0TacPCAE09_1, Pi0TacPCAE09_1Config
from openpi.models.motion_field_corrector import TactileFastCorrector10_1
from openpi.shared import array_typing as at


_FAST_ROLLOUT_STEPS = 4


@dataclasses.dataclass(frozen=True)
class Pi0TacPCAE10_1Config(Pi0TacPCAE09_1Config):
    """10-1 = 09-1 slow-fast, but the fast corrector consumes a cumulative optical-flow FIELD.

    Inherits fast_hidden/band_hidden from 09-1; adds the flow-field window shape (n_tac, flow_hw).
    """

    n_tac: int = 5        # causal history length of the flow-field window (~0.15-0.2 s @30Hz)
    flow_hw: int = 64     # sparse spatial sampling of the (u,v) field

    @override
    def create(self, rng: at.KeyArrayLike):
        return Pi0TacPCAE10_1(self, rngs=nnx.Rngs(rng))


class Pi0TacPCAE10_1(Pi0TacPCAE09_1):
    def __init__(self, config: Pi0TacPCAE10_1Config, rngs: nnx.Rngs):


        super().__init__(config, rngs=rngs)
        self.n_tac = int(config.n_tac)
        self.flow_hw = int(config.flow_hw)
        self.fast_corrector = TactileFastCorrector10_1(
            n=self.action_horizon,
            d=self.action_dim,
            k=self.num_tactile_experts,
            n_tac=self.n_tac,
            flow_hw=self.flow_hw,
            hidden=int(config.fast_hidden),
            band_hidden=int(config.band_hidden),
            state_dim=self.action_dim,
            rngs=rngs,
        )

    # ---- cumulative optical-flow FIELD window (fallback: zeros) ----------------------------
    def _flow_field_sequence(self, obs: _model.Observation):
        """-> [b, n_tac, flow_hw, flow_hw, 2] cumulative optical-flow (u,v) field window.

        FALLBACK: real per-step flow-FIELD data is not yet plumbed into the Observation (a
        [T,64,64,2] field cannot ride in the 09 state tail -- it needs a proper observation modality
        / sidecar). We therefore return ZEROS of the target shape (float32). The corrector's
        zero-init residual head makes this an exact no-op, so the model builds and smoke-tests
        cleanly. TODO: read a real cumulative flow-field window (see ``Pi0TacPCAE10_1Seq``).
        """
        b = obs.state.shape[0]
        return jnp.zeros((b, self.n_tac, self.flow_hw, self.flow_hw, 2), dtype=jnp.float32)

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        rng_slow, rng_fast = jax.random.split(rng)

        # 1) EXACT slow flow-matching loss (delegated to the 08 SLOW expert) -> [*b, ah].
        #    NOTE: call the 08 slow loss DIRECTLY, NOT super() -- super() is Pi0TacPCAE09_1, whose
        #    compute_loss ALSO runs its scalar fast corrector through self.fast_corrector (now the
        #    10-1 FIELD corrector, which expects a [b,n_tac,hw,hw,2] field, not a [b,N,2] scalar).
        #    Mirroring how 09_1 delegates its slow loss to its own 08 super(), we bypass 09 here.
        loss_slow = Pi0TacPCAE08Stage.compute_loss(self, rng_slow, observation, actions, train=train)

        # 1b) Slow expert's own base chunk via a few-step Euler ODE, fully detached (grandparent
        #     rollout, NOT self.sample_actions which would apply the fast corrector twice).
        a_base = jax.lax.stop_gradient(
            Pi0TacPCAE08Stage.sample_actions(self, rng_fast, observation, num_steps=_FAST_ROLLOUT_STEPS)
        )

        # 2) stage posterior + flow-FIELD window + proprio -> direction-aware fast corrector.
        p = self.compute_stage_posterior(observation)                    # [b, K]
        flow_seq = self._flow_field_sequence(observation)                # [b, n_tac, hw, hw, 2]
        proprio = observation.state[..., : self.action_dim]              # [b, action_dim]
        a_hat = self.fast_corrector(a_base, flow_seq, proprio, p)        # [b, N, d]

        # 3) fast reconstruction loss vs GT actions, per-(b, ah) to match the slow shape.
        loss_fast = jnp.mean(jnp.square(a_hat - actions), axis=-1)       # [*b, ah]

        # 4) joint loss (trainer .mean() -> mean(loss_slow) + mean(loss_fast)).
        return loss_slow + loss_fast

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps=10,
        noise=None,
    ) -> _model.Actions:
        a_base = Pi0TacPCAE08Stage.sample_actions(
            self, rng, observation, num_steps=num_steps, noise=noise
        )
        p = self.compute_stage_posterior(observation)
        flow_seq = self._flow_field_sequence(observation)
        proprio = observation.state[..., : self.action_dim]
        return self.fast_corrector(a_base, flow_seq, proprio, p)

"""09-1 GuidedVTLA -- SLOW + FAST joint model (single-pass training), PROPRIO-AWARE fast."""
from __future__ import annotations

import dataclasses

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

import openpi.models.model as _model
from openpi.models.contact_routing_policy import Pi0TacPCAE08Stage, Pi0TacPCAE08StageConfig
from openpi.models.state_conditioned_corrector import TactileFastCorrector09_1
from openpi.shared import array_typing as at


_FAST_ROLLOUT_STEPS = 4


@dataclasses.dataclass(frozen=True)
class Pi0TacPCAE09_1Config(Pi0TacPCAE08StageConfig):
    """09-1 = 08 slow expert + proprio-aware frequency-domain fast corrector."""

    fast_hidden: int = 128
    band_hidden: int = 32

    @override
    def create(self, rng: at.KeyArrayLike):
        return Pi0TacPCAE09_1(self, rngs=nnx.Rngs(rng))


class Pi0TacPCAE09_1(Pi0TacPCAE08Stage):
    def __init__(self, config: Pi0TacPCAE09_1Config, rngs: nnx.Rngs):
        super().__init__(config, rngs=rngs)
        self.fast_corrector = TactileFastCorrector09_1(
            n=self.action_horizon,
            d=self.action_dim,
            k=self.num_tactile_experts,
            hidden=int(config.fast_hidden),
            band_hidden=int(config.band_hidden),
            state_dim=self.action_dim,
            rngs=rngs,
        )

    # ---- per-step tactile-flow scalar sequence (fallback: single-frame broadcast) ----------
    def _tactile_flow_sequence(self, obs: _model.Observation):
        """-> [b, N, 2] per-step [transient, cumulative] tactile-flow scalars.

        TODO: real per-step tactile sequence. The fruits07 Observation carries only single-frame
        tactile images, so the single-frame [transient, cumulative] scalars are broadcast over the
        action horizon N. When the training pipeline exposes extended_obs.cam_tactile (an
        action-horizon tactile sequence, cf. ur7e_tac_pcae_rdp_resgate_policy), replace this with a
        real per-step _flow_grid_scalar over that sequence.
        """
        current, prev, initial = self._get_tactile_images(obs)
        _, (frame_diff_gray, accum_diff_gray) = self._build_tactile_stack(current, prev, initial)
        tran = jnp.clip(self._flow_grid_scalar(frame_diff_gray), 0.0, 1.0)   # [b] transient
        cumu = jnp.clip(self._flow_grid_scalar(accum_diff_gray), 0.0, 1.0)   # [b] cumulative
        scal = jnp.stack([tran, cumu], axis=-1)                             # [b, 2]
        return einops.repeat(scal, "b c -> b n c", n=self.action_horizon)   # [b, N, 2] broadcast

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        rng_slow, rng_fast = jax.random.split(rng)

        # 1) EXACT slow flow-matching loss (delegated) -> [*b, ah].
        loss_slow = super().compute_loss(rng_slow, observation, actions, train=train)

        # 1b) Slow expert's own base chunk via a few-step Euler ODE (same machinery as
        #     sample_actions), fully detached so the fast loss never back-props into the slow.
        #     Call the grandparent (SLOW) rollout, NOT self.sample_actions (which would apply the
        #     fast corrector a second time).
        a_base = jax.lax.stop_gradient(
            Pi0TacPCAE08Stage.sample_actions(self, rng_fast, observation, num_steps=_FAST_ROLLOUT_STEPS)
        )

        # 2) stage posterior + tactile-flow sequence + proprio -> fast corrector.
        p = self.compute_stage_posterior(observation)            # [b, K]
        tac_seq = self._tactile_flow_sequence(observation)       # [b, N, 2]
        proprio = observation.state[..., : self.action_dim]      # [b, action_dim]
        a_hat = self.fast_corrector(a_base, tac_seq, proprio, p)  # [b, N, d]

        # 3) fast reconstruction loss vs GT actions, per-(b, ah) to match the slow shape.
        loss_fast = jnp.mean(jnp.square(a_hat - actions), axis=-1)   # [*b, ah]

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
        # Base (08 slow) call must resolve to the grandparent's ODE rollout, NOT this override.
        a_base = Pi0TacPCAE08Stage.sample_actions(
            self, rng, observation, num_steps=num_steps, noise=noise
        )
        p = self.compute_stage_posterior(observation)
        tac_seq = self._tactile_flow_sequence(observation)
        proprio = observation.state[..., : self.action_dim]
        return self.fast_corrector(a_base, tac_seq, proprio, p)

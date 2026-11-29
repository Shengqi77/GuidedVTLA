"""11_final_1 SIM,  fast expert over the tactile RGB streams."""
from __future__ import annotations

import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

import openpi.models.model as _model
from openpi.models.pi0_tac_11_final_1_sim_stage_xsq import Pi0Tac11Final1SimStage
from openpi.models.pi0_tac_11_final_1_sim_stage_xsq import Pi0Tac11Final1SimStageConfig
from openpi.models.tactile_fast_11_final_1_simrgb_xsq import TactileFastCorrector11Final1SimRGB
from openpi.shared import array_typing as at

_FAST_ROLLOUT_STEPS = 4


@dataclasses.dataclass(frozen=True)
class Pi0Tac11Final1SimRGBConfig(Pi0Tac11Final1SimStageConfig):
    n_tac: int = 5
    tac_hw: int = 128          # what the sidecar actually stores; the 224 upsize is undone
    fast_hidden: int = 128
    tcn_hidden: int = 128
    feat_dim: int = 512
    m_low: int = 8

    @override
    def create(self, rng: at.KeyArrayLike):
        return Pi0Tac11Final1SimRGB(self, rngs=nnx.Rngs(rng))


class Pi0Tac11Final1SimRGB(Pi0Tac11Final1SimStage):
    def __init__(self, config: Pi0Tac11Final1SimRGBConfig, rngs: nnx.Rngs):
        super().__init__(config, rngs=rngs)
        self.n_tac = int(config.n_tac)
        self.tac_hw = int(config.tac_hw)
        self.m_low = int(config.m_low)
        self.fast_corrector = TactileFastCorrector11Final1SimRGB(
            n=self.action_horizon,
            d=self.action_dim,
            guidance_dim=self.guidance_dim,
            m_low=self.m_low,
            n_tac=self.n_tac,
            flow_hw=self.tac_hw,          # the encoder's spatial size
            hidden=int(config.fast_hidden),
            state_dim=self.action_dim,
            feat_dim=int(config.feat_dim),
            tcn_hidden=int(config.tcn_hidden),
            rngs=rngs,
        )

    def _tac_rgb_sequence(self, obs: _model.Observation):
        """-> [b, n_tac, tac_hw, tac_hw, 6], channels 0:3 left RGB, 3:6 right RGB.

        Reads the causal window keys from the RAW observation and undoes the 224x224 upsize the
        shared image pipeline applies, so the ResNet sees the resolution actually stored. Missing
        keys -> zeros, which the zero-init residual head turns into an exact no-op.
        """
        kl = [f"tac_l_{i}" for i in range(self.n_tac)]
        kr = [f"tac_r_{i}" for i in range(self.n_tac)]
        if not all(k in obs.images for k in kl + kr):
            b = obs.state.shape[0]
            return jnp.zeros((b, self.n_tac, self.tac_hw, self.tac_hw, 6), dtype=jnp.float32)
        left = jnp.stack([obs.images[k] for k in kl], axis=1).astype(jnp.float32)
        right = jnp.stack([obs.images[k] for k in kr], axis=1).astype(jnp.float32)
        both = jnp.concatenate([left[..., :3], right[..., :3]], axis=-1)   # [b,n_tac,h,w,6]
        b, nt, h, w, c = both.shape
        if h != self.tac_hw or w != self.tac_hw:
            both = jax.image.resize(both, (b, nt, self.tac_hw, self.tac_hw, c), method="linear")
        return both

    @override
    def compute_loss(self, rng, observation, actions, *, train: bool = False):
        rng_slow, rng_fast = jax.random.split(rng)
        loss_slow = Pi0Tac11Final1SimStage.compute_loss(self, rng_slow, observation, actions,
                                                        train=train)
        a_base = jax.lax.stop_gradient(
            Pi0Tac11Final1SimStage.sample_actions(self, rng_fast, observation,
                                                  num_steps=_FAST_ROLLOUT_STEPS))
        t_pro = self.compute_shared_guidance(observation)
        tac_seq = self._tac_rgb_sequence(observation)
        proprio = observation.state[..., : self.action_dim]
        a_hat = self.fast_corrector(a_base, tac_seq, proprio, t_pro)
        loss_fast = jnp.mean(jnp.square(a_hat - actions), axis=-1)
        # action_mse is the ONLY term comparable across flow sources; flow_loss is not, because
        # u_t = x_0 - actions shrinks with the source. See the patch script's docstring.
        aux = {"action_mse": jnp.mean(loss_fast), "flow_loss": jnp.mean(loss_slow)}
        return loss_slow + loss_fast, aux

    @override
    def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        a_base = Pi0Tac11Final1SimStage.sample_actions(
            self, rng, observation, num_steps=num_steps, noise=noise)
        t_pro = self.compute_shared_guidance(observation)
        tac_seq = self._tac_rgb_sequence(observation)
        proprio = observation.state[..., : self.action_dim]
        return self.fast_corrector(a_base, tac_seq, proprio, t_pro)

    def diagnose(self, observation: _model.Observation):
        tran, cumu = self.compute_tactile_scalars(observation)
        t_pro = self.compute_shared_guidance(observation)
        p = self.compute_stage_posterior(observation)
        g_r = self.fast_corrector.contact_gate(t_pro, jnp.float32).reshape(-1)
        return {"tran": tran, "cumu": cumu, "t_pro": t_pro, "p": p, "g_r": g_r}

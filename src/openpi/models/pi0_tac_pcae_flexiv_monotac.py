"""Flexiv single-tactile Stage2 slow policy with a MONOTONE visual-FiLM gate."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models import pi0_tac_pcae_flexiv_monotac_config
from openpi.models.pi0_tac_pcae import Pi0TacPCAE


class Pi0TacPCAEFlexivMonoTac(Pi0TacPCAE):
    def __init__(
        self,
        config: pi0_tac_pcae_flexiv_monotac_config.Pi0TacPCAEFlexivMonoTacConfig,
        rngs: nnx.Rngs,
    ):
        super().__init__(config, rngs=rngs)
        self.gate_k_raw = nnx.Param(jnp.asarray(config.gate_k_init, dtype=jnp.float32))
        self.gate_tau = nnx.Param(jnp.asarray(config.gate_tau_init, dtype=jnp.float32))

    def compute_tactile_layer_film(self, obs):
        # Same as parent up to the gate; only the gate becomes structurally monotone.
        current, prev, initial = self._get_tactile_images(obs)
        tactile_stack, (frame_diff_gray, accum_diff_gray) = self._build_tactile_stack(current, prev, initial)

        tactile_tokens = self.tactile_encoder(tactile_stack)
        tactile_emb = jnp.mean(tactile_tokens, axis=1)

        frame_diff_mean = jnp.mean(frame_diff_gray, axis=(-2, -1)) * self.tactile_diff_scale
        accum_diff_mean = jnp.mean(accum_diff_gray, axis=(-2, -1)) * self.tactile_diff_scale
        diff_feat = jnp.stack([frame_diff_mean, accum_diff_mean], axis=-1)  # [b, 2]

        diff_emb = nnx.swish(self.diff_in(diff_feat))
        diff_emb = nnx.swish(self.diff_out(diff_emb))

        film_input = jnp.concatenate([tactile_emb, diff_emb.astype(tactile_emb.dtype)], axis=-1)
        h = nnx.swish(self.film_in(film_input))
        h = nnx.swish(self.film_out(h))

        layer_ids = jnp.eye(self.siglip_depth, dtype=h.dtype)
        layer_emb = self.layer_proj(layer_ids)
        layer_h = nnx.swish(h[:, None, :] + layer_emb[None, :, :])

        gamma = self.gamma_head(layer_h)
        beta = self.beta_head(layer_h)


        diff_strength = jnp.sum(diff_feat, axis=-1, keepdims=True)  # [b, 1]
        k = jax.nn.softplus(self.gate_k_raw.value) + 1e-4
        g = jax.nn.sigmoid(k * (diff_strength - self.gate_tau.value)).astype(gamma.dtype)  # [b, 1]
        gate = jnp.broadcast_to(g[:, None, :], (g.shape[0], self.siglip_depth, 1))  # [b, depth, 1]

        return (
            jnp.swapaxes(gamma, 0, 1),
            jnp.swapaxes(beta, 0, 1),
            jnp.swapaxes(gate, 0, 1),
        )

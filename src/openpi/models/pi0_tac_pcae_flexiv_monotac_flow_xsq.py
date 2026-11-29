"""Flow-representation Stage2 model: 432-grid-SUM tactile scalar (replaces whole-image mean)."""
from __future__ import annotations

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp

import openpi.models.model as _model
from openpi.models.pi0_tac_pcae_flexiv_monotac import Pi0TacPCAEFlexivMonoTac


class Pi0TacPCAEFlexivMonoTacFlow(Pi0TacPCAEFlexivMonoTac):
    def __init__(self, config, rngs: nnx.Rngs):
        super().__init__(config, rngs=rngs)

        self._flow_nx = int(getattr(config, "flow_grid_nx", 24))
        self._flow_ny = int(getattr(config, "flow_grid_ny", 18))
        self._flow_margin = float(getattr(config, "flow_margin", 0.06))
        self._flow_min_rad = float(getattr(config, "flow_min_rad", 0.125))
        self._flow_norm = float(getattr(config, "flow_norm", 10.0))

    def _flow_grid_scalar(self, diff_gray):
        """diff_gray: [..., H, W] in [0,1]. -> [...]: SUM over 24x18 grid of values >= min_rad, / flow_norm."""
        h = diff_gray.shape[-2]
        w = diff_gray.shape[-1]
        mx = int(w * self._flow_margin)
        my = int(h * self._flow_margin)
        xs = jnp.linspace(mx, w - 1 - mx, self._flow_nx).astype(jnp.int32)
        ys = jnp.linspace(my, h - 1 - my, self._flow_ny).astype(jnp.int32)
        gx, gy = jnp.meshgrid(xs, ys)
        gx = gx.reshape(-1)
        gy = gy.reshape(-1)
        v = diff_gray[..., gy, gx]                      # [..., 432]
        v = jnp.where(v >= self._flow_min_rad, v, 0.0)
        return jnp.sum(v, axis=-1) / self._flow_norm    # [...]

    def compute_tactile_layer_film(self, obs: _model.Observation):
        current, prev, initial = self._get_tactile_images(obs)
        tactile_stack, (frame_diff_gray, accum_diff_gray) = self._build_tactile_stack(current, prev, initial)

        tactile_tokens = self.tactile_encoder(tactile_stack)
        tactile_emb = jnp.mean(tactile_tokens, axis=1)

        # 432-grid-SUM scalars (replaces whole-image mean).
        frame_diff_mean = self._flow_grid_scalar(frame_diff_gray) * self.tactile_diff_scale
        accum_diff_mean = self._flow_grid_scalar(accum_diff_gray) * self.tactile_diff_scale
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
        g = jax.nn.sigmoid(k * (diff_strength - self.gate_tau.value)).astype(gamma.dtype)
        gate = jnp.broadcast_to(g[:, None, :], (g.shape[0], self.siglip_depth, 1))
        return (jnp.swapaxes(gamma, 0, 1), jnp.swapaxes(beta, 0, 1), jnp.swapaxes(gate, 0, 1))

    def compute_tactile_route_weights(self, obs: _model.Observation):
        current, prev, initial = self._get_tactile_images(obs)
        _, (frame_diff_gray, accum_diff_gray) = self._build_tactile_stack(current, prev, initial)
        frame_diff_mean = self._flow_grid_scalar(frame_diff_gray)
        accum_diff_mean = self._flow_grid_scalar(accum_diff_gray)
        route_features = jnp.stack(
            [jnp.clip(frame_diff_mean, 0.0, 1.0), jnp.clip(accum_diff_mean, 0.0, 1.0)], axis=-1
        )
        route_hidden = nnx.swish(self.tactile_route_in(route_features))
        route_logits = self.tactile_route_out(route_hidden)
        route_logits = jnp.clip(route_logits, -self.tactile_route_logit_clip, self.tactile_route_logit_clip)
        route_weights = jax.nn.softmax(route_logits / self.tactile_route_temperature, axis=-1)
        route_len = self.action_horizon if self.pi05 else self.action_horizon + 1
        return einops.repeat(route_weights, "b e -> b t e", t=route_len)


class Pi0TacPCAEFlexivMonoTacFlowNoVisFilm(Pi0TacPCAEFlexivMonoTacFlow):
    """Ablation#1 on the flow representation: no tactile->visual FiLM; flow MoE route kept."""

    def compute_tactile_layer_film(self, obs: _model.Observation):  # type: ignore[override]
        return None

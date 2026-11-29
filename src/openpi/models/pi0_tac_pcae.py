import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_tac_pcae_config
import openpi.models.gemma_tactile_moe as _gemma
import openpi.models.siglip_tacdiff_layer_film as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class TactilePatchEncoder(nnx.Module):
    """Lightweight JAX tactile patch encoder for TacDiff layer-FiLM v2."""

    def __init__(self, *, patch_size: int, in_channels: int, out_features: int, rngs: nnx.Rngs):
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_features = out_features
        self.patch_proj = nnx.Linear(patch_size * patch_size * in_channels, out_features, rngs=rngs)
        self.post_proj = nnx.Linear(out_features, out_features, rngs=rngs)

    def __call__(self, tactile_stack):
        patch_size = self.patch_size
        height, width = tactile_stack.shape[1:3]
        if height % patch_size != 0 or width % patch_size != 0:
            raise ValueError(f"Tactile image shape {(height, width)} must be divisible by patch_size={patch_size}")

        patches = einops.rearrange(
            tactile_stack,
            "b (h ph) (w pw) c -> b (h w) (ph pw c)",
            ph=patch_size,
            pw=patch_size,
        )
        tokens = self.patch_proj(patches)
        tokens = nnx.swish(tokens)
        return self.post_proj(tokens)


class Pi0TacPCAE(_model.BaseModel):
    """TacDiff perception + tactile-MoE action expert PI0/PI05 slow policy."""

    def __init__(self, config: pi0_tac_pcae_config.Pi0TacPCAEConfig, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        self.tactile_stack_mode = config.tactile_stack_mode
        self.tactile_diff_scale = config.tactile_diff_scale
        self.num_tactile_experts = config.num_tactile_experts
        self.tactile_route_temperature = config.tactile_route_temperature
        self.tactile_route_logit_clip = config.tactile_route_logit_clip

        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        action_expert_config.num_tactile_experts = config.num_tactile_experts
        siglip_config = _siglip.decode_variant(config.siglip_variant)
        self.siglip_depth = siglip_config["depth"]
        self.siglip_width = siglip_config["width"]
        film_hidden_width = config.film_hidden_width or self.siglip_width

        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant=config.siglip_variant,
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        fake_image = next(iter(config.fake_obs().images.values()))
        dummy_layer_film = (
            jnp.zeros((self.siglip_depth, fake_image.shape[0], self.siglip_width), dtype=jnp.float32),
            jnp.zeros((self.siglip_depth, fake_image.shape[0], self.siglip_width), dtype=jnp.float32),
            jnp.zeros((self.siglip_depth, fake_image.shape[0], 1), dtype=jnp.float32),
        )
        img.lazy_init(fake_image, train=False, layer_film=dummy_layer_film, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)

        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
        self.tactile_route_in = nnx.Linear(2, action_expert_config.width, rngs=rngs)
        self.tactile_route_out = nnx.Linear(action_expert_config.width, max(1, config.num_tactile_experts), rngs=rngs)

        tactile_in_channels = 3 if config.tactile_stack_mode == "gray" else 9
        self.tactile_encoder = TactilePatchEncoder(
            patch_size=config.tactile_patch_size,
            in_channels=tactile_in_channels,
            out_features=film_hidden_width,
            rngs=rngs,
        )
        self.diff_in = nnx.Linear(2, config.diff_hidden_width, rngs=rngs)
        self.diff_out = nnx.Linear(config.diff_hidden_width, config.diff_hidden_width, rngs=rngs)
        self.film_in = nnx.Linear(film_hidden_width + config.diff_hidden_width, film_hidden_width, rngs=rngs)
        self.film_out = nnx.Linear(film_hidden_width, film_hidden_width, rngs=rngs)
        self.layer_proj = nnx.Linear(self.siglip_depth, film_hidden_width, rngs=rngs)
        self.gate_head = nnx.Linear(film_hidden_width, 1, rngs=rngs)
        self.gamma_head = nnx.Linear(
            film_hidden_width,
            self.siglip_width,
            kernel_init=jax.nn.initializers.zeros,
            bias_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )
        self.beta_head = nnx.Linear(
            film_hidden_width,
            self.siglip_width,
            kernel_init=jax.nn.initializers.zeros,
            bias_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )

        self.deterministic = True

    def _get_tactile_images(self, obs: _model.Observation):
        required_keys = ("tactile_current", "tactile_prev", "tactile_initial")
        missing = [key for key in required_keys if key not in obs.images]
        if missing:
            raise ValueError(f"Missing tactile image keys for TacDiff-FiLM: {missing}")
        return (obs.images["tactile_current"], obs.images["tactile_prev"], obs.images["tactile_initial"])

    def _build_tactile_stack(self, current, prev, initial):
        current = _to_unit_float(current)
        prev = _to_unit_float(prev)
        initial = _to_unit_float(initial)

        if self.tactile_stack_mode == "gray":
            current_gray = _rgb_to_gray(current)
            prev_gray = _rgb_to_gray(prev)
            initial_gray = _rgb_to_gray(initial)
            frame_diff = jnp.abs(current_gray - prev_gray)
            accum_diff = jnp.abs(current_gray - initial_gray)
            tactile_stack = jnp.stack([current_gray, frame_diff, accum_diff], axis=-1)
            diff_for_stats = (frame_diff, accum_diff)
        else:
            frame_diff_rgb = jnp.abs(current - prev)
            accum_diff_rgb = jnp.abs(current - initial)
            tactile_stack = jnp.concatenate([current, frame_diff_rgb, accum_diff_rgb], axis=-1)
            diff_for_stats = (_rgb_to_gray(frame_diff_rgb), _rgb_to_gray(accum_diff_rgb))

        return tactile_stack, diff_for_stats

    def compute_tactile_layer_film(self, obs: _model.Observation):
        current, prev, initial = self._get_tactile_images(obs)
        tactile_stack, (frame_diff_gray, accum_diff_gray) = self._build_tactile_stack(current, prev, initial)

        tactile_tokens = self.tactile_encoder(tactile_stack)
        tactile_emb = jnp.mean(tactile_tokens, axis=1)

        frame_diff_mean = jnp.mean(frame_diff_gray, axis=(-2, -1)) * self.tactile_diff_scale
        accum_diff_mean = jnp.mean(accum_diff_gray, axis=(-2, -1)) * self.tactile_diff_scale
        diff_feat = jnp.stack([frame_diff_mean, accum_diff_mean], axis=-1)

        diff_emb = self.diff_in(diff_feat)
        diff_emb = nnx.swish(diff_emb)
        diff_emb = self.diff_out(diff_emb)
        diff_emb = nnx.swish(diff_emb)

        film_input = jnp.concatenate([tactile_emb, diff_emb.astype(tactile_emb.dtype)], axis=-1)
        h = self.film_in(film_input)
        h = nnx.swish(h)
        h = self.film_out(h)
        h = nnx.swish(h)

        layer_ids = jnp.eye(self.siglip_depth, dtype=h.dtype)
        layer_emb = self.layer_proj(layer_ids)
        layer_h = nnx.swish(h[:, None, :] + layer_emb[None, :, :])

        gamma = self.gamma_head(layer_h)
        beta = self.beta_head(layer_h)
        gate = jax.nn.sigmoid(self.gate_head(layer_h))
        return (
            jnp.swapaxes(gamma, 0, 1),
            jnp.swapaxes(beta, 0, 1),
            jnp.swapaxes(gate, 0, 1),
        )

    def compute_tactile_route_weights(
        self, obs: _model.Observation
    ) -> at.Float[at.Array, "b ah e"]:
        current, prev, initial = self._get_tactile_images(obs)
        _, (frame_diff_gray, accum_diff_gray) = self._build_tactile_stack(current, prev, initial)

        frame_diff_mean = jnp.mean(frame_diff_gray, axis=(-2, -1))
        accum_diff_mean = jnp.mean(accum_diff_gray, axis=(-2, -1))
        route_features = jnp.stack(
            [
                jnp.clip(frame_diff_mean, 0.0, 1.0),
                jnp.clip(accum_diff_mean, 0.0, 1.0),
            ],
            axis=-1,
        )

        route_hidden = self.tactile_route_in(route_features)
        route_hidden = nnx.swish(route_hidden)
        route_logits = self.tactile_route_out(route_hidden)
        route_logits = jnp.clip(route_logits, -self.tactile_route_logit_clip, self.tactile_route_logit_clip)
        route_weights = jax.nn.softmax(route_logits / self.tactile_route_temperature, axis=-1)
        route_len = self.action_horizon if self.pi05 else self.action_horizon + 1
        return einops.repeat(route_weights, "b e -> b t e", t=route_len)

    @at.typecheck
    def embed_prefix(
        self,
        obs: _model.Observation,
        layer_film=None,
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False, layer_film=layer_film)
            tokens.append(image_tokens)
            input_mask.append(einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1]))
            ar_mask += [False] * image_tokens.shape[1]

        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b"]
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        if self.pi05:
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    def flow_source(self, rng, observation, shape):
        """Source of the flow: the x_t=1 endpoint the velocity field transports from.

        Default is N(0,I), which is what the two call sites did inline before this hook existed,
        so overriding nothing changes nothing. A subclass may return ``mu + sigma * eps`` to start
        the flow near the target chunk; both the training pairing and the sampling rollout go
        through here, so train and inference cannot silently disagree about the source.
        """
        return jax.random.normal(rng, shape)

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        layer_film = self.compute_tactile_layer_film(observation)
        tactile_route_weights = self.compute_tactile_route_weights(observation)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = self.flow_source(noise_rng, observation, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation, layer_film)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens],
            mask=attn_mask,
            positions=positions,
            adarms_cond=[None, adarms_cond],
            tactile_route_weights=tactile_route_weights,
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        return jnp.mean(jnp.square(v_t - u_t), axis=-1)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> _model.Actions:
        layer_film = self.compute_tactile_layer_film(observation)
        tactile_route_weights = self.compute_tactile_route_weights(observation)
        observation = _model.preprocess_observation(None, observation, train=False)

        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = self.flow_source(rng, observation, (batch_size, self.action_horizon, self.action_dim))

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation, layer_film)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm(
            [prefix_tokens, None],
            mask=prefix_attn_mask,
            positions=positions,
            tactile_route_weights=None,
        )

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
                tactile_route_weights=tactile_route_weights,
            )
            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0


def _to_unit_float(image):
    return jnp.asarray(image, dtype=jnp.float32) / 2.0 + 0.5


def _rgb_to_gray(image):
    return 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]

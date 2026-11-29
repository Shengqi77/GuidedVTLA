"""10-1 GuidedVTLA -- FAST expert: DIRECTION-AWARE reactive corrector on a cumulative optical-flow FIELD."""
from __future__ import annotations

import flax.nnx as nnx
import jax
import jax.numpy as jnp


from openpi.models.state_conditioned_corrector import _dct_matrix


_GN_GROUPS = 32


class _BasicBlock(nnx.Module):
    """ResNet BasicBlock (two 3x3 convs) with GroupNorm + swish and an optional 1x1 downsample."""

    def __init__(self, in_ch: int, out_ch: int, stride: int, *, rngs: nnx.Rngs):
        self.conv1 = nnx.Conv(in_ch, out_ch, (3, 3), strides=stride, padding=((1, 1), (1, 1)),
                              use_bias=False, rngs=rngs)
        self.gn1 = nnx.GroupNorm(out_ch, num_groups=_GN_GROUPS, rngs=rngs)
        self.conv2 = nnx.Conv(out_ch, out_ch, (3, 3), strides=1, padding=((1, 1), (1, 1)),
                              use_bias=False, rngs=rngs)
        self.gn2 = nnx.GroupNorm(out_ch, num_groups=_GN_GROUPS, rngs=rngs)
        self.has_down = (stride != 1) or (in_ch != out_ch)
        if self.has_down:
            self.down_conv = nnx.Conv(in_ch, out_ch, (1, 1), strides=stride, padding="VALID",
                                      use_bias=False, rngs=rngs)
            self.down_gn = nnx.GroupNorm(out_ch, num_groups=_GN_GROUPS, rngs=rngs)

    def __call__(self, x):
        identity = x
        y = nnx.swish(self.gn1(self.conv1(x)))
        y = self.gn2(self.conv2(y))
        if self.has_down:
            identity = self.down_gn(self.down_conv(x))
        return nnx.swish(y + identity)


class _ResNet18(nnx.Module):
    """ResNet18 (layers [2,2,2,2]) in flax.nnx, GroupNorm everywhere, channels-last.

    First conv adapted to ``in_ch`` (=2 for the u,v flow field). Global-average-pooled to a
    ``feat_dim`` (=512) vector. Input [b,H,W,in_ch] -> output [b, feat_dim].
    """

    def __init__(self, *, in_ch: int = 2, feat_dim: int = 512, rngs: nnx.Rngs):
        self.conv1 = nnx.Conv(in_ch, 64, (7, 7), strides=2, padding=((3, 3), (3, 3)),
                              use_bias=False, rngs=rngs)
        self.gn1 = nnx.GroupNorm(64, num_groups=_GN_GROUPS, rngs=rngs)
        # layers [2,2,2,2]; widths 64/128/256/512; first block of a stage carries the stride.
        self.layer1 = [_BasicBlock(64, 64, 1, rngs=rngs), _BasicBlock(64, 64, 1, rngs=rngs)]
        self.layer2 = [_BasicBlock(64, 128, 2, rngs=rngs), _BasicBlock(128, 128, 1, rngs=rngs)]
        self.layer3 = [_BasicBlock(128, 256, 2, rngs=rngs), _BasicBlock(256, 256, 1, rngs=rngs)]
        self.layer4 = [_BasicBlock(256, 512, 2, rngs=rngs), _BasicBlock(512, 512, 1, rngs=rngs)]
        assert feat_dim == 512, "ResNet18 GAP width is 512; pass feat_dim=512."
        self.feat_dim = int(feat_dim)

    def __call__(self, x):
        x = nnx.swish(self.gn1(self.conv1(x)))                       # [b,32,32,64] for 64x64 input
        x = nnx.max_pool(x, window_shape=(3, 3), strides=(2, 2),
                         padding=((1, 1), (1, 1)))                   # [b,16,16,64]
        for blk in self.layer1:
            x = blk(x)
        for blk in self.layer2:
            x = blk(x)
        for blk in self.layer3:
            x = blk(x)
        for blk in self.layer4:
            x = blk(x)                                              # [b,2,2,512]
        return jnp.mean(x, axis=(1, 2))                             # global average pool -> [b,512]


class TactileFastCorrector10_1(nnx.Module):
    """Direction-aware frequency-domain tactile fast corrector (see module docstring).

    __call__(a_base [b,n,d], flow_seq [b,n_tac,flow_hw,flow_hw,2], proprio [b,state_dim], p [b,k])
        -> a_hat [b,n,d].

    ``flow_seq`` is a CAUSAL history window of cumulative optical-flow (u,v) FIELDS sampled at
    flow_hw x flow_hw. ``proprio`` is the single-frame proprioceptive state. ``p`` is the K-way stage
    posterior (proactive guidance, still scalar-derived). Zero-init residual head => a_hat == a_base
    at init regardless of flow_seq.
    """

    def __init__(self, *, n: int, d: int, k: int, n_tac: int = 5, flow_hw: int = 64,
                 hidden: int = 128, band_hidden: int = 32, state_dim: int = 8,
                 feat_dim: int = 512, tcn_hidden: int = 128, rngs: nnx.Rngs):
        self.n = int(n)
        self.d = int(d)
        self.k = int(k)
        self.n_tac = int(n_tac)
        self.flow_hw = int(flow_hw)
        self.hidden = int(hidden)
        self.state_dim = int(state_dim)
        self.feat_dim = int(feat_dim)
        self.tcn_hidden = int(tcn_hidden)

        # --- per-frame spatial encoder: ResNet18 (2-channel u,v input) ---------------------
        self.resnet = _ResNet18(in_ch=2, feat_dim=self.feat_dim, rngs=rngs)

        # --- causal TCN over the n_tac axis (2 layers, kernel 3, left-pad only) ------------
        #   tcn0: feat_dim -> tcn_hidden (dims change => no residual on this layer)
        #   tcn1: tcn_hidden -> tcn_hidden (+ residual add)
        self.tcn0 = nnx.Conv(self.feat_dim, self.tcn_hidden, (3,), strides=1, padding="VALID",
                             rngs=rngs)
        self.tcn0_gn = nnx.GroupNorm(self.tcn_hidden, num_groups=_GN_GROUPS, rngs=rngs)
        self.tcn1 = nnx.Conv(self.tcn_hidden, self.tcn_hidden, (3,), strides=1, padding="VALID",
                             rngs=rngs)
        self.tcn1_gn = nnx.GroupNorm(self.tcn_hidden, num_groups=_GN_GROUPS, rngs=rngs)
        self._tcn_kernel = 3

        # --- hand-written GRU over the n_tac TCN features (input dim = tcn_hidden) ----------
        # nnx.Linear only (no nnx.GRUCell) so no PRNG key leaks into the param tree.
        self.gru_zr = nnx.Linear(self.tcn_hidden + hidden, 2 * hidden, rngs=rngs)
        self.gru_h = nnx.Linear(self.tcn_hidden + hidden, hidden, rngs=rngs)

        # --- ZERO-init residual head: [h ; proprio] -> n*d time-domain residual -------------
        # Zero kernel+bias => r == 0 at init => a_hat == a_base (no-op) regardless of flow input.
        self.res_head = nnx.Linear(
            hidden + self.state_dim, self.n * self.d,
            kernel_init=jax.nn.initializers.zeros,
            bias_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )


        self.band_in = nnx.Linear(k, band_hidden, rngs=rngs)
        self.band_out = nnx.Linear(band_hidden, n, rngs=rngs)
        self.gate_lin = nnx.Linear(k, 1, rngs=rngs)

    # ---- causal 1D conv layer: left-pad (kernel-1) only, VALID conv, GN + swish ------------
    def _causal_conv(self, conv, gn, x):
        """x:[b, L, C_in] -> [b, L, C_out]; causal (no future leakage)."""
        pad = self._tcn_kernel - 1
        xp = jnp.pad(x, ((0, 0), (pad, 0), (0, 0)))                 # left pad on the PAST side only
        y = conv(xp)                                               # VALID => length back to L
        return nnx.swish(gn(y))

    # ---- one hand-written GRU step --------------------------------------------------------
    def _gru_step(self, h, x_t):
        """h:[b,H], x_t:[b,tcn_hidden] -> new_h:[b,H]."""
        xh = jnp.concatenate([x_t, h], axis=-1)
        zr = jax.nn.sigmoid(self.gru_zr(xh))
        z, r = jnp.split(zr, 2, axis=-1)
        xrh = jnp.concatenate([x_t, r * h], axis=-1)
        h_tilde = jnp.tanh(self.gru_h(xrh))
        return (1.0 - z) * h + z * h_tilde

    def __call__(self, a_base, flow_seq, proprio, p):
        b = a_base.shape[0]
        dtype = a_base.dtype
        dct = _dct_matrix(self.n, dtype)                           # [N_modes, N_time] constant

        # --- per-frame ResNet18 encode (deploy: this is the CACHED step) --------------------
        f = flow_seq.astype(dtype)                                 # [b, n_tac, hw, hw, 2]
        f = f.reshape(b * self.n_tac, self.flow_hw, self.flow_hw, 2)   # channels-last for nnx.Conv
        feat = self.resnet(f)                                      # [b*n_tac, feat_dim]
        feat = feat.reshape(b, self.n_tac, self.feat_dim)         # [b, n_tac, feat_dim]

        # --- causal TCN (temporal mixing over n_tac) --------------------------------------
        t = self._causal_conv(self.tcn0, self.tcn0_gn, feat)      # [b, n_tac, tcn_hidden]
        t = t + self._causal_conv(self.tcn1, self.tcn1_gn, t)     # residual add
        tcn = t                                                    # [b, n_tac, tcn_hidden]

        # --- hand-written GRU scan over the n_tac TCN features -> final hidden --------------
        xs = jnp.swapaxes(tcn, 0, 1)                               # [n_tac, b, tcn_hidden]
        h0 = jnp.zeros((b, self.hidden), dtype)
        h_final, _ = jax.lax.scan(lambda h, x_t: (self._gru_step(h, x_t), None), h0, xs)  # [b,H]

        # --- zero-init residual head over [h ; proprio] -> r [b, n, d] ----------------------
        hp = jnp.concatenate([h_final, proprio.astype(dtype)], axis=-1)   # [b, H+state_dim]
        r = self.res_head(hp).reshape(b, self.n, self.d)          # [b, n, d]  (zero at init)


        d_c = jnp.einsum("kn,bnd->bkd", dct, r)                    # coefficient residual dC
        c_base = jnp.einsum("kn,bnd->bkd", dct, a_base)           # C_base = DCT(a_base)
        c_base = jax.lax.stop_gradient(c_base)                    # detach the slow expert

        band = jax.nn.sigmoid(self.band_out(nnx.swish(self.band_in(p))))   # [b, N] per-mode gate
        g_r = jax.nn.sigmoid(self.gate_lin(p))[:, None, :]                 # [b, 1, 1] contact gate

        c_hat = c_base + g_r * (band[:, :, None] * d_c)           # [b, N, d]
        a_hat = jnp.einsum("kn,bkd->bnd", dct, c_hat)            # IDCT = M.T @ C_hat
        return a_hat

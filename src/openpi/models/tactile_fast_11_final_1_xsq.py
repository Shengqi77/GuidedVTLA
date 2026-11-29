"""11_final_1 GuidedVTLA -- FAST expert: low-band spectral refinement gated by the SHARED guidance."""
from __future__ import annotations

import flax.nnx as nnx
import jax
import jax.numpy as jnp


from openpi.models.tactile_fast_09_1_state_xsq import _dct_matrix
from openpi.models.tactile_fast_10_1_flowfield_xsq import _GN_GROUPS
from openpi.models.tactile_fast_10_1_flowfield_xsq import _ResNet18


class TactileFastCorrector11Final1(nnx.Module):
    """Low-band, guidance-gated frequency-domain tactile corrector.

    __call__(a_base [b,n,d], flow_seq [b,n_tac,hw,hw,2], proprio [b,state_dim],
             t_pro [b,guidance_dim]) -> a_hat [b,n,d]

    ``t_pro`` is the shared proactive guidance from the slow expert's stage head
    (``Pi0Tac11Final1Stage.compute_shared_guidance``), NOT the K-way posterior.
    """

    def __init__(self, *, n: int, d: int, guidance_dim: int, m_low: int,
                 n_tac: int = 5, flow_hw: int = 64, hidden: int = 128,
                 state_dim: int = 8, feat_dim: int = 512, tcn_hidden: int = 128,
                 rngs: nnx.Rngs):
        self.n = int(n)
        self.d = int(d)
        self.guidance_dim = int(guidance_dim)
        self.m_low = int(m_low)
        if not 0 < self.m_low <= self.n:
            raise ValueError(f"m_low must be in (0, n]; got {m_low} with n={n}")
        self.n_tac = int(n_tac)
        self.flow_hw = int(flow_hw)
        self.hidden = int(hidden)
        self.state_dim = int(state_dim)
        self.feat_dim = int(feat_dim)
        self.tcn_hidden = int(tcn_hidden)

        # --- per-frame spatial encoder (identical to 10_1) --------------------------------
        self.resnet = _ResNet18(in_ch=2, feat_dim=self.feat_dim, rngs=rngs)

        # --- causal TCN over the n_tac axis (identical to 10_1) ---------------------------
        self.tcn0 = nnx.Conv(self.feat_dim, self.tcn_hidden, (3,), strides=1, padding="VALID",
                             rngs=rngs)
        self.tcn0_gn = nnx.GroupNorm(self.tcn_hidden, num_groups=_GN_GROUPS, rngs=rngs)
        self.tcn1 = nnx.Conv(self.tcn_hidden, self.tcn_hidden, (3,), strides=1, padding="VALID",
                             rngs=rngs)
        self.tcn1_gn = nnx.GroupNorm(self.tcn_hidden, num_groups=_GN_GROUPS, rngs=rngs)
        self._tcn_kernel = 3

        # --- hand-written GRU (nnx.Linear only; no PRNG key in the param tree) ------------
        self.gru_zr = nnx.Linear(self.tcn_hidden + hidden, 2 * hidden, rngs=rngs)
        self.gru_h = nnx.Linear(self.tcn_hidden + hidden, hidden, rngs=rngs)

        # --- ZERO-init residual head: [T_rea ; proprio] -> n*d time-domain residual --------
        self.res_head = nnx.Linear(
            hidden + self.state_dim, self.n * self.d,
            kernel_init=jax.nn.initializers.zeros,
            bias_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )

        # --- contact gate g_R, conditioned on the SHARED GUIDANCE (no band mask) ----------
        self.gate_lin = nnx.Linear(self.guidance_dim, 1, rngs=rngs)

    # ---- causal 1D conv: left-pad (kernel-1) only, VALID conv, GN + swish -----------------
    def _causal_conv(self, conv, gn, x):
        pad = self._tcn_kernel - 1
        xp = jnp.pad(x, ((0, 0), (pad, 0), (0, 0)))
        return nnx.swish(gn(conv(xp)))

    def _gru_step(self, h, x_t):
        xh = jnp.concatenate([x_t, h], axis=-1)
        zr = jax.nn.sigmoid(self.gru_zr(xh))
        z, r = jnp.split(zr, 2, axis=-1)
        xrh = jnp.concatenate([x_t, r * h], axis=-1)
        h_tilde = jnp.tanh(self.gru_h(xrh))
        return (1.0 - z) * h + z * h_tilde

    # ---- reactive tactile feedback T_rea (exposed for the correspondence diagnostic) ------
    def encode_tactile(self, flow_seq, dtype):
        """flow_seq [b, n_tac, hw, hw, 2] -> T_rea [b, hidden]."""
        b = flow_seq.shape[0]
        f = flow_seq.astype(dtype).reshape(b * self.n_tac, self.flow_hw, self.flow_hw, 2)
        feat = self.resnet(f).reshape(b, self.n_tac, self.feat_dim)
        t = self._causal_conv(self.tcn0, self.tcn0_gn, feat)
        t = t + self._causal_conv(self.tcn1, self.tcn1_gn, t)
        xs = jnp.swapaxes(t, 0, 1)                                  # [n_tac, b, tcn_hidden]
        h0 = jnp.zeros((b, self.hidden), dtype)
        h_final, _ = jax.lax.scan(lambda h, x_t: (self._gru_step(h, x_t), None), h0, xs)
        return h_final                                              # [b, hidden] = T_rea

    # ---- contact gate (pure function of the shared guidance; the curve to plot) -----------
    def contact_gate(self, t_pro, dtype):
        """t_pro [b, guidance_dim] -> g_R [b, 1, 1] in (0,1)."""
        return jax.nn.sigmoid(self.gate_lin(t_pro.astype(dtype)))[:, None, :]

    def __call__(self, a_base, flow_seq, proprio, t_pro):
        b = a_base.shape[0]
        dtype = a_base.dtype
        dct = _dct_matrix(self.n, dtype)                            # [N_modes, N_time]

        t_rea = self.encode_tactile(flow_seq, dtype)                # [b, hidden]
        hp = jnp.concatenate([t_rea, proprio.astype(dtype)], axis=-1)
        r = self.res_head(hp).reshape(b, self.n, self.d)            # [b, n, d]  (zero at init)

        # --- to the coefficient domain -----------------------------------------------------
        d_c = jnp.einsum("kn,bnd->bkd", dct, r)                     # coefficient residual
        c_base = jnp.einsum("kn,bnd->bkd", dct, a_base)
        c_base = jax.lax.stop_gradient(c_base)                      # detach the slow expert

        # --- HARD low-band truncation + contact gate ---------------------------------------
        g_r = self.contact_gate(t_pro, dtype)                       # [b, 1, 1]
        delta = g_r * d_c[:, : self.m_low, :]                       # [b, m_low, d]
        c_hat = c_base.at[:, : self.m_low, :].add(delta)            # modes >= m_low untouched

        return jnp.einsum("kn,bkd->bnd", dct, c_hat)                # IDCT

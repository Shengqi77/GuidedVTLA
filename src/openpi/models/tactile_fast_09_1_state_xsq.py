"""09-1 GuidedVTLA -- FAST expert: proprioceptive-state-aware freq-domain tactile corrector."""
from __future__ import annotations

import flax.nnx as nnx
import jax
import jax.numpy as jnp


def _dct_matrix(n: int, dtype=jnp.float32):
    """Orthonormal DCT-II analysis matrix ``M`` [n_modes, n_time].

    Matches ``scipy.fft.dct(numpy.eye(n), axis=0, norm="ortho")``:
        M[k, t] = a_k * cos(pi * (t + 0.5) * k / n),   a_0 = sqrt(1/n), a_{k>0} = sqrt(2/n).
    Analysis  C = M @ a  (DCT along time);  synthesis a = M.T @ C  (IDCT), since M is orthonormal.
    """
    k = jnp.arange(n)[:, None]          # mode index
    t = jnp.arange(n)[None, :]          # time index
    mat = jnp.cos(jnp.pi * (t + 0.5) * k / n)
    scale = jnp.where(k == 0, jnp.sqrt(1.0 / n), jnp.sqrt(2.0 / n))
    return (mat * scale).astype(dtype)


class TactileFastCorrector09_1(nnx.Module):
    """Proprio-aware frequency-domain tactile fast corrector (see module docstring).

    __call__(a_base [b,N,d], tac_seq [b,N,2], proprio [b,state_dim], p [b,K]) -> a_hat [b,N,d].

    ``tac_seq`` is the per-step [transient, cumulative] tactile-flow scalar sequence. When only
    single-frame scalars are reachable (the current fruits07 Observation), the caller broadcasts
    the single-frame [transient, cumulative] over the horizon N (see the model's compute_loss).
    ``proprio`` is the single-frame proprioceptive state, broadcast over N inside __call__.
    """

    def __init__(self, *, n: int, d: int, k: int, hidden: int = 128, band_hidden: int = 32,
                 state_dim: int = 8, rngs: nnx.Rngs):
        self.n = int(n)
        self.d = int(d)
        self.k = int(k)
        self.hidden = int(hidden)
        self.state_dim = int(state_dim)

        # Hand-written GRU (2 Linear layers) unrolled over the per-step
        # [transient, cumulative, proprio] input (dim 2 + state_dim). nnx.Linear uses rngs only at
        # init and stores NO key, so the state tree stays free of PRNG-key leaves (unlike
        # nnx.GRUCell, which retains its rngs).
        #   gru_zr: [x ; h] (2+state_dim+H) -> [z ; r] (2H)      update + reset gates
        #   gru_h : [x ; r*h] (2+state_dim+H) -> h~ (H)          candidate
        self.gru_zr = nnx.Linear(2 + self.state_dim + hidden, 2 * hidden, rngs=rngs)
        self.gru_h = nnx.Linear(2 + self.state_dim + hidden, hidden, rngs=rngs)

        # ZERO-init residual head: GRU hidden -> per-step [d] time-domain correction.
        # Zero kernel+bias => correction == 0 at init => dC == 0 => a_hat == a_base (no-op start).
        self.res_head = nnx.Linear(
            hidden, d,
            kernel_init=jax.nn.initializers.zeros,
            bias_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )

        # Learnable band mask M(p): p[K] -> band_hidden -> [N] -> sigmoid (one gate per DCT mode).
        self.band_in = nnx.Linear(k, band_hidden, rngs=rngs)
        self.band_out = nnx.Linear(band_hidden, n, rngs=rngs)

        # Contact gate g_R: p[K] -> 1 -> sigmoid (scalar per sample).
        self.gate_lin = nnx.Linear(k, 1, rngs=rngs)

    def _gru_step(self, h, x_t):
        """One GRU step. h:[b,H], x_t:[b,2+state_dim] -> new_h:[b,H]."""
        xh = jnp.concatenate([x_t, h], axis=-1)                # [b, 2+state_dim+H]
        zr = jax.nn.sigmoid(self.gru_zr(xh))                   # [b, 2H]
        z, r = jnp.split(zr, 2, axis=-1)                       # each [b, H]
        xrh = jnp.concatenate([x_t, r * h], axis=-1)           # [b, 2+state_dim+H]
        h_tilde = jnp.tanh(self.gru_h(xrh))                    # [b, H]
        return (1.0 - z) * h + z * h_tilde                     # [b, H]

    def __call__(self, a_base, tac_seq, proprio, p):
        b = a_base.shape[0]
        dtype = a_base.dtype
        dct = _dct_matrix(self.n, dtype)                       # [N_modes, N_time] constant

        # --- GRU unroll over the (proprio-augmented) tactile-flow sequence (scan over time) ---
        pro = jnp.broadcast_to(proprio[:, None, :].astype(dtype), (b, self.n, self.state_dim))
        xs_in = jnp.concatenate([tac_seq.astype(dtype), pro], axis=-1)  # [b, N, 2+state_dim]
        xs = jnp.swapaxes(xs_in, 0, 1)                         # [N, b, 2+state_dim]
        h0 = jnp.zeros((b, self.hidden), dtype)

        def body(h, x_t):
            new_h = self._gru_step(h, x_t)
            r_t = self.res_head(new_h)                         # [b, d]  (zero at init)
            return new_h, r_t

        _, ys = jax.lax.scan(body, h0, xs)                     # ys: [N, b, d]
        r = jnp.swapaxes(ys, 0, 1)                             # [b, N, d] time-domain correction

        # --- DCT along time -----------------------------------------------------------------
        d_c = jnp.einsum("kn,bnd->bkd", dct, r)                # coefficient residual dC [b,N,d]
        c_base = jnp.einsum("kn,bnd->bkd", dct, a_base)        # C_base = DCT(a_base)
        c_base = jax.lax.stop_gradient(c_base)                 # detach slow expert

        # --- band mask + contact gate -------------------------------------------------------
        band = jax.nn.sigmoid(self.band_out(nnx.swish(self.band_in(p))))   # [b, N] per-mode gate
        g_r = jax.nn.sigmoid(self.gate_lin(p))[:, None, :]                 # [b, 1, 1] contact gate

        c_hat = c_base + g_r * (band[:, :, None] * d_c)        # [b, N, d]
        a_hat = jnp.einsum("kn,bkd->bnd", dct, c_hat)          # IDCT = M.T @ C_hat
        return a_hat

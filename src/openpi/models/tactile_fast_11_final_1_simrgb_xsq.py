"""11_final_1 SIM two-stream fast expert -- ONE encoder, applied to each finger."""
from __future__ import annotations

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models.tactile_fast_10_1_flowfield_xsq import _GN_GROUPS
from openpi.models.tactile_fast_10_1_flowfield_xsq import _ResNet18
from openpi.models.tactile_fast_11_final_1_xsq import TactileFastCorrector11Final1


class TactileFastCorrector11Final1SimRGB(TactileFastCorrector11Final1):
    """Two-stream tactile encoder; everything after the encoder is the parent's, untouched.

    __call__(a_base [b,n,d], flow_seq [b,n_tac,hw,hw,2*stream_ch], proprio [b,state_dim],
             t_pro [b,guidance_dim]) -> a_hat [b,n,d]   -- inherited verbatim.
    """

    def __init__(self, *, stream_ch: int = 3, **kw):
        rngs = kw["rngs"]
        super().__init__(**kw)
        self.stream_ch = int(stream_ch)
        # Replace the parent's single-stream field encoder. Its instances are discarded here,
        # before any use.
        self.resnet = _ResNet18(in_ch=self.stream_ch, feat_dim=self.feat_dim, rngs=rngs)
        # Per-frame descriptor is now [left_512 ; right_512] = 1024 wide.
        self.tcn0 = nnx.Conv(2 * self.feat_dim, self.tcn_hidden, (3,), strides=1,
                             padding="VALID", rngs=rngs)
        self.tcn0_gn = nnx.GroupNorm(self.tcn_hidden, num_groups=_GN_GROUPS, rngs=rngs)

    def encode_tactile(self, flow_seq, dtype):
        """flow_seq [b, n_tac, hw, hw, 2*stream_ch] -> T_rea [b, hidden].

        Both sides go through ``self.resnet`` -- one module, two calls, hence one set of weights.
        """
        b = flow_seq.shape[0]
        x = flow_seq.astype(dtype)
        hw, c = self.flow_hw, self.stream_ch
        left = x[..., 0:c].reshape(b * self.n_tac, hw, hw, c)
        right = x[..., c:2 * c].reshape(b * self.n_tac, hw, hw, c)
        f_l = self.resnet(left)                                     # [b*n_tac, 512]
        f_r = self.resnet(right)                                    # shared weights
        feat = jnp.concatenate([f_l, f_r], axis=-1).reshape(b, self.n_tac, 2 * self.feat_dim)

        t = self._causal_conv(self.tcn0, self.tcn0_gn, feat)
        t = t + self._causal_conv(self.tcn1, self.tcn1_gn, t)
        xs = jnp.swapaxes(t, 0, 1)                                  # [n_tac, b, tcn_hidden]
        h0 = jnp.zeros((b, self.hidden), dtype)
        h_final, _ = jax.lax.scan(lambda h, x_t: (self._gru_step(h, x_t), None), h0, xs)
        return h_final                                              # [b, hidden] = T_rea

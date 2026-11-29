"""GuidedVTLA signed RGB simulation implementation."""
import numpy as np
import marker_scalar_feat_08_1_sim_xsq as original

K_TRANS = original.K_TRANS
K_CUM = original.K_CUM
BIAS_NPZ = original.BIAS_NPZ

class MarkerScalarFeaturizer(original.MarkerScalarFeaturizer):
    def __init__(self, bias_npz=None, k_trans=None, k_cum=None, **kwargs):
        super().__init__(bias_npz=BIAS_NPZ if bias_npz is None else bias_npz,
                         k_trans=K_TRANS if k_trans is None else k_trans,
                         k_cum=K_CUM if k_cum is None else k_cum, **kwargs)

    def reset(self):
        super().reset()
        self._previous_normalized_cumulative = None

    def step(self, markers):
        values = super().step(markers)
        current = float(values[1])
        previous = self._previous_normalized_cumulative
        values[0] = 0.0 if previous is None else (current - previous) * self.k_cum / self.k_trans
        self._previous_normalized_cumulative = current
        return values

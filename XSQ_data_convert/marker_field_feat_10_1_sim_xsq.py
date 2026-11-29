"""Shared marker -> DISPLACEMENT-FIELD featuriser for UniVTAC-sim 10-1."""
from __future__ import annotations

import numpy as np


import marker_scalar_feat_08_1_sim_xsq as F

GR, GC, N_USED = F.GR, F.GC, F.N_USED          # 7, 9, 63
SENSORS = F.SENSORS                            # ("left", "right")
FIELD_ROWS, FIELD_COLS, FIELD_CH = GR, 2 * GC, 2   # combined field = [7, 18, 2]
FIELD_LEN = FIELD_ROWS * FIELD_COLS * FIELD_CH      # 252 floats per frame


class MarkerFieldFeaturizer:
    """Stateful per-episode 方案B FIELD featuriser (latches nn_scale per side; reset() per episode).

    ``step(markers)`` -> np.float32 [7, 18, 2] combined (left|right) displacement field for one frame.
    """

    def __init__(self, bias_npz=None, init_tol_px: float = F.INIT_TOL_PX):
        # bias_npz=None selects the anchor-free cur - cur[0] reference, for tasks whose gripper
        # never opens so the unloaded gel is never observed. Same branch as the scalar module.
        if bias_npz is None:
            self.bias, self.init_ref = None, None
        else:
            self.bias, self.init_ref = F.load_bias(bias_npz)
        self.init_tol = float(init_tol_px)
        self.reset()

    def reset(self) -> None:
        self._s = {s: None for s in SENSORS}     # nn_scale latched from frame-0 init per episode
        self._cur0 = {s: None for s in SENSORS}  # per-episode anchor for the no-bias path

    def _side_field(self, side: str, marr: np.ndarray) -> np.ndarray:
        """(2,64,2) -> [7,9,2] displacement field, 方案B with a bias or anchor-free without."""
        init, cur = F._split_markers(marr)                       # [7,9,2], [7,9,2]
        if self._s[side] is None:
            if self.bias is not None:
                dev = float(np.abs(init - self.init_ref[side]).max())
                if dev > self.init_tol:
                    raise ValueError(f"[field-featuriser] {side}: frame-0 init deviation "
                                     f"{dev:.4f}px > {self.init_tol}; borrowed bias does not apply")
            self._s[side] = F.nn_scale(init)
            self._cur0[side] = cur.copy()        # latched once per episode, with nn_scale
        s = self._s[side]
        if self.bias is None:
            return (cur - self._cur0[side]) / s                  # anchor-free signed field
        return (cur - init - self.bias[side]) / s                # [7,9,2] signed field

    def step(self, markers: dict) -> np.ndarray:
        """markers = {'left': (2,64,2), 'right': (2,64,2)} -> [7,18,2] float32 combined field.

        Sides concatenated along the COLUMN axis (left | right); NOT magnitude, NOT averaged."""
        fields = []
        for side in SENSORS:
            if side not in markers or markers[side] is None:
                raise ValueError(f"[field-featuriser] missing markers for side {side!r}")
            fields.append(self._side_field(side, markers[side]))   # [7,9,2]
        combined = np.concatenate(fields, axis=1)                  # [7, 18, 2]  (left | right)
        return combined.astype(np.float32)


def episode_field_from_arrays(markers_by_side: dict) -> np.ndarray:
    """Offline: markers_by_side = {'left': (T,2,64,2), 'right': (T,2,64,2)} -> (T,7,18,2) field.

    Loops step() frame-by-frame after reset(), so the offline sidecar is byte-identical to what the
    online serve produces tick-by-tick."""
    feat = MarkerFieldFeaturizer()
    feat.reset()
    T = markers_by_side["left"].shape[0]
    out = np.empty((T, FIELD_ROWS, FIELD_COLS, FIELD_CH), np.float32)
    for t in range(T):
        out[t] = feat.step({s: markers_by_side[s][t] for s in SENSORS})
    return out


def episode_field_from_hdf5(h5_path: str) -> np.ndarray:
    import h5py
    with h5py.File(h5_path, "r") as f:
        m = {s: np.asarray(f[f"tactile/{s}_tactile/marker"][:], np.float64) for s in SENSORS}
    return episode_field_from_arrays(m)

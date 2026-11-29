"""Shared marker -> [transient, cumulative] featuriser for UniVTAC-sim 08-1."""
from __future__ import annotations

import numpy as np

GR, GC, N_USED = 7, 9, 63
SENSORS = ("left", "right")
INIT_TOL_PX = 1.0
BIAS_NPZ = None

# LOCKED normalization constants (identical to the offline sidecars the model trained on).
K_TRANS = 0.032100
K_CUM = 0.061200


def nn_scale(init0: np.ndarray) -> float:
    d_row = np.linalg.norm(init0[1:, :] - init0[:-1, :], axis=-1).ravel()
    d_col = np.linalg.norm(init0[:, 1:] - init0[:, :-1], axis=-1).ravel()
    s = float(np.median(np.concatenate([d_row, d_col])))
    return s if (np.isfinite(s) and s > 1e-9) else 1.0


def load_bias(path: str = BIAS_NPZ):
    z = np.load(path, allow_pickle=True)
    bias = {"left": np.asarray(z["left"], np.float64), "right": np.asarray(z["right"], np.float64)}
    init_ref = {"left": np.asarray(z["init_ref_left"], np.float64),
                "right": np.asarray(z["init_ref_right"], np.float64)}
    return bias, init_ref


def _split_markers(marr: np.ndarray):
    """(2,64,2) -> (init(7,9,2), cur(7,9,2))."""
    marr = np.asarray(marr, np.float64)
    init = marr[0, :N_USED].reshape(GR, GC, 2)
    cur = marr[1, :N_USED].reshape(GR, GC, 2)
    return init, cur


class MarkerScalarFeaturizer:
    """Stateful per-tick 方案B featuriser (holds prev_cur per side; reset() per episode)."""

    def __init__(self, bias_npz: str = BIAS_NPZ, k_trans: float = K_TRANS, k_cum: float = K_CUM,
                 init_tol_px: float = INIT_TOL_PX):
        # bias_npz=None selects the ORIGINAL cur - cur[0] anchor, for tasks whose gripper never
        # opens so a bias cannot be calibrated (ViTacDyna's sensor_pooled_3in1 does the same).
        if bias_npz is None:
            self.bias, self.init_ref = None, None
        else:
            self.bias, self.init_ref = load_bias(bias_npz)
        self.k_trans, self.k_cum, self.init_tol = k_trans, k_cum, init_tol_px
        self._checked = False
        self.reset()

    def reset(self) -> None:
        self._prev = {s: None for s in SENSORS}
        self._cur0 = {s: None for s in SENSORS}   # per-episode anchor for the no-bias path
        self._s = {s: None for s in SENSORS}          # nn_scale latched from frame-0 init per episode

    def _side(self, side: str, marr: np.ndarray):
        init, cur = _split_markers(marr)


        self._dev = getattr(self, "_dev", {"left": 0.0, "right": 0.0})
        if self._s[side] is None:
            if self.bias is not None:
                dev = float(np.abs(init - self.init_ref[side]).max())
                self._dev[side] = dev
                if dev > self.init_tol:
                    raise ValueError(f"[featuriser] {side}: frame-0 init deviation {dev:.4f}px > "
                                     f"{self.init_tol}; borrowed bias does not apply")
            self._s[side] = nn_scale(init)
            self._cur0[side] = cur.copy()          # latch the episode's first frame
        s = self._s[side]
        if self.bias is None:
            # Anchor-free: deformation relative to where THIS EPISODE started. Removes the constant
            # baseline that cur - init would keep, which is what K normalisation would otherwise
            # squeeze the signal against.
            A = (cur - self._cur0[side]) / s
        else:
            A = (cur - init - self.bias[side]) / s
        cumulative = float(np.linalg.norm(A, axis=-1).mean())
        prev = self._prev[side]
        if prev is None:
            transient = 0.0
        else:
            D = (cur - prev) / s
            transient = float(np.linalg.norm(D, axis=-1).mean())
        self._prev[side] = cur
        return transient, cumulative, self._dev[side]

    def step(self, markers: dict) -> np.ndarray:
        """markers = {'left': (2,64,2), 'right': (2,64,2)} -> np.float32 [transient, cumulative]
        (normalized by K_*; NOT clipped -- the model clips to [0,1])."""
        tr_s, cm_s = [], []
        for side in SENSORS:
            if side not in markers or markers[side] is None:
                raise ValueError(f"[featuriser] missing markers for side {side!r}")
            t, c, _ = self._side(side, markers[side])
            tr_s.append(t); cm_s.append(c)
        transient = float(np.mean(tr_s)) / self.k_trans
        cumulative = float(np.mean(cm_s)) / self.k_cum
        return np.asarray([transient, cumulative], dtype=np.float32)


def episode_scalars_from_arrays(markers_by_side: dict) -> np.ndarray:
    """Offline: markers_by_side = {'left': (T,2,64,2), 'right': (T,2,64,2)} -> (T,2) [trans,cum].

    Loops step() frame-by-frame after reset(), so the offline sidecar is byte-identical to what the
    online serve produces tick-by-tick."""
    feat = MarkerScalarFeaturizer()
    feat.reset()
    T = markers_by_side["left"].shape[0]
    out = np.empty((T, 2), np.float32)
    for t in range(T):
        out[t] = feat.step({s: markers_by_side[s][t] for s in SENSORS})
    return out


def episode_scalars_from_hdf5(h5_path: str) -> np.ndarray:
    import h5py
    with h5py.File(h5_path, "r") as f:
        m = {s: np.asarray(f[f"tactile/{s}_tactile/marker"][:], np.float64) for s in SENSORS}
    return episode_scalars_from_arrays(m)

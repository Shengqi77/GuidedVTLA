"""Offline per-step tactile-motion scalar sidecar for UniVTAC *simulation* insert_tube."""
from __future__ import annotations

import argparse
import glob
import json
import os

import h5py
import numpy as np

import marker_scalar_feat_08_1_sim_xsq as F   # SHARED 方案B featuriser (offline == online)


def episode_files(src_dir):
    fs = glob.glob(os.path.join(src_dir, "*.hdf5"))
    if not fs:
        raise FileNotFoundError(f"no *.hdf5 under {src_dir}")
    return sorted(fs, key=lambda p: (0, int(os.path.basename(p)[:-5])) if os.path.basename(p)[:-5].isdigit() else (1, p))


def measure(files, bias_npz):
    """Report raw (pre-K) 方案B episode-peak medians, so K_TRANS/K_CUM can be locked to fruits07."""
    tr_pk, cm_pk, devs = [], [], []
    # Anchor-free tasks have no calibration lattice, so there is nothing to measure the
    # deviation against; the K calibration itself does not need init_ref.
    init_ref = None if bias_npz is None else F.load_bias(bias_npz)[1]
    for p in files:
        with h5py.File(p, "r") as f:
            mk = {s: np.asarray(f[f"tactile/{s}_tactile/marker"][:], np.float64) for s in F.SENSORS}
        # raw scalars = featuriser with K=1 (no global normalization)
        feat = F.MarkerScalarFeaturizer(bias_npz=bias_npz, k_trans=1.0, k_cum=1.0)
        feat.reset()
        T = mk["left"].shape[0]
        raw = np.stack([feat.step({s: mk[s][t] for s in F.SENSORS}) for t in range(T)])
        tr_pk.append(raw[:, 0].max()); cm_pk.append(raw[:, 1].max())
        for s in F.SENSORS:
            init0 = mk[s][0, 0, :63].reshape(7, 9, 2)
            if init_ref is not None:
                devs.append(float(np.abs(init0 - init_ref[s]).max()))
    print(f"[measure] episodes={len(files)}  max init dev={(max(devs) if devs else float('nan')):.6f}px (tol {F.INIT_TOL_PX})")
    print(f"[measure] transient RAW ep-peak median={np.median(tr_pk):.4f} -> K_TRANS={np.median(tr_pk)/0.83:.4f} (target peak 0.83)")
    print(f"[measure] cumulative RAW ep-peak median={np.median(cm_pk):.4f} -> K_CUM={np.median(cm_pk):.4f} (target peak 1.0)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default="/path/to/project-data")
    ap.add_argument("--out", required=False)
    ap.add_argument("--bias-npz", default=None)  # None -> anchor-free cur-cur[0] path
    ap.add_argument("--measure", action="store_true")
    a = ap.parse_args()
    files = episode_files(a.src_dir)

    if a.measure:
        measure(files, a.bias_npz)
        return

    assert a.out, "--out required unless --measure"
    os.makedirs(a.out, exist_ok=True)
    print(f"=== 方案B MARKER SCALAR SIDECAR (shared featuriser) ===  src={a.src_dir} out={a.out}")
    print(f"    bias={a.bias_npz}  K_TRANS={F.K_TRANS}  K_CUM={F.K_CUM}")
    recs, n_vary = [], 0
    for ep, p in enumerate(files):
        seq = F.episode_scalars_from_hdf5(p)            # SHARED math (== online serve)
        np.save(os.path.join(a.out, f"episode_{ep:06d}.npy"), seq)
        c = np.clip(seq[:, 1], 0, 1)
        rec = {"ep": ep, "T": int(seq.shape[0]), "cum_max": float(seq[:, 1].max()),
               "cum_min": float(seq[:, 1].min()), "cum_std": float(seq[:, 1].std()),
               "trans_max": float(seq[:, 0].max()), "contact_frac": float((c > 0.2).mean())}
        recs.append(rec); n_vary += int(rec["cum_std"] > 1e-3)
        if ep < 3 or ep == len(files) - 1:
            print(f"ep{ep}: T={rec['T']} cum[min={rec['cum_min']:.3f} max={rec['cum_max']:.3f} std={rec['cum_std']:.3f}] "
                  f"trans_max={rec['trans_max']:.3f} contact_frac={rec['contact_frac']:.3f}")
    agg = {"num_episodes": len(files), "cum_source": "fangB_cur_minus_init_minus_bias",
           "shared_featurizer": "marker_scalar_feat_08_1_sim_xsq", "bias_npz": a.bias_npz,
           "K_TRANS": F.K_TRANS, "K_CUM": F.K_CUM,
           "cum_max_median": float(np.median([r["cum_max"] for r in recs])),
           "cum_min_median": float(np.median([r["cum_min"] for r in recs])),
           "trans_max_median": float(np.median([r["trans_max"] for r in recs])),
           "contact_frac_mean": float(np.mean([r["contact_frac"] for r in recs])),
           "frac_episodes_time_varying_cum": n_vary / max(len(files), 1)}
    with open(os.path.join(a.out, "_stats.json"), "w") as fh:
        json.dump({"aggregate": agg, "per_episode": recs}, fh, indent=2)
    print(json.dumps(agg, indent=2))
    print(f"SIDECAR_DONE time_varying_cum={n_vary}/{len(files)}")


if __name__ == "__main__":
    main()

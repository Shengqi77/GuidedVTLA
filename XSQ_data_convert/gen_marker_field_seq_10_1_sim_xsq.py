"""Offline per-step marker DISPLACEMENT-FIELD sidecar for UniVTAC *simulation* insert_tube."""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

import marker_field_feat_10_1_sim_xsq as FF   # SHARED 方案B FIELD featuriser (offline == online)


def episode_files(src_dir):
    fs = glob.glob(os.path.join(src_dir, "*.hdf5"))
    if not fs:
        raise FileNotFoundError(f"no *.hdf5 under {src_dir}")
    return sorted(fs, key=lambda p: (0, int(os.path.basename(p)[:-5])) if os.path.basename(p)[:-5].isdigit() else (1, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default="/path/to/project-data")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = episode_files(a.src_dir)

    os.makedirs(a.out, exist_ok=True)
    print(f"=== 方案B MARKER FIELD SIDECAR (shared featuriser) ===  src={a.src_dir} out={a.out}")
    print(f"    field per frame = [{FF.FIELD_ROWS},{FF.FIELD_COLS},{FF.FIELD_CH}] (left|right concat)")
    recs, n_vary = [], 0
    for ep, p in enumerate(files):
        seq = FF.episode_field_from_hdf5(p)                        # (T,7,18,2) SHARED math == serve
        np.save(os.path.join(a.out, f"episode_{ep:06d}.npy"), seq)
        mag = np.linalg.norm(seq, axis=-1)                        # (T,7,18) per-marker magnitude
        rec = {"ep": ep, "T": int(seq.shape[0]), "mag_max": float(mag.max()),
               "mag_mean": float(mag.mean()), "field_std": float(seq.std()),
               # direction spread: std of the per-frame mean displacement direction over time.
               "dir_std": float(seq.reshape(seq.shape[0], -1, 2).mean(axis=1).std())}
        recs.append(rec); n_vary += int(rec["field_std"] > 1e-3)
        if ep < 3 or ep == len(files) - 1:
            print(f"ep{ep}: T={rec['T']} |A|[max={rec['mag_max']:.3f} mean={rec['mag_mean']:.3f}] "
                  f"field_std={rec['field_std']:.3f} dir_std={rec['dir_std']:.3f}")
    agg = {"num_episodes": len(files), "field_source": "fangB_cur_minus_init_minus_bias_FIELD",
           "shared_featurizer": "marker_field_feat_10_1_sim_xsq",
           "field_shape": [FF.FIELD_ROWS, FF.FIELD_COLS, FF.FIELD_CH],
           "two_side_combine": "spatial_concat_columns_left_right",
           "mag_max_median": float(np.median([r["mag_max"] for r in recs])),
           "mag_mean_median": float(np.median([r["mag_mean"] for r in recs])),
           "frac_episodes_time_varying_field": n_vary / max(len(files), 1)}
    with open(os.path.join(a.out, "_stats.json"), "w") as fh:
        json.dump({"aggregate": agg, "per_episode": recs}, fh, indent=2)
    print(json.dumps(agg, indent=2))
    print(f"FIELD_SIDECAR_DONE time_varying_field={n_vary}/{len(files)}")


if __name__ == "__main__":
    main()

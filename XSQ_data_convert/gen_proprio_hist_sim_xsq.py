"""Per-episode proprioceptive-history sidecar for the A2A source."""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--norm-stats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=os.environ.get(
        "HF_LEROBOT_HOME", "/path/to/project-data"))
    a = ap.parse_args()

    with open(a.norm_stats) as f:
        st = json.load(f)["norm_stats"]["state"]
    q01 = np.asarray(st["q01"], dtype=np.float64)
    q99 = np.asarray(st["q99"], dtype=np.float64)
    print("norm stats: state dim %d" % len(q01))

    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.root, a.repo, "data", "chunk-*", "*.parquet")))
    if not files:
        raise SystemExit("no parquet under " + os.path.join(a.root, a.repo, "data"))

    n, lens = 0, {}
    for f in files:
        df = pd.read_parquet(f)
        for ep, g in df.groupby("episode_index"):
            g = g.sort_values("frame_index")
            s = np.stack(g["observation.state"].to_numpy()).astype(np.float64)   # [T, D]
            d = s.shape[-1]
            sn = (s - q01[:d]) / (q99[:d] - q01[:d] + 1e-6) * 2.0 - 1.0
            np.save(os.path.join(a.out, "episode_%06d.npy" % int(ep)),
                    sn.astype(np.float32))
            lens[int(ep)] = len(sn)
            n += 1

    print("wrote %d episodes; frames %d..%d" % (n, min(lens.values()), max(lens.values())))


    sample = np.load(os.path.join(a.out, "episode_%06d.npy" % min(lens)))
    print("sanity: normalised range [%.3f, %.3f] (expect roughly [-1, 1])"
          % (sample.min(), sample.max()))
    print("OK -> " + a.out)


main()

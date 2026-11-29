"""Tactile-RGB sidecar for arm A, generated DIRECTLY from the sim HDF5."""
import argparse
import glob
import json
import os
import re

import cv2
import h5py
import numpy as np

def episode_lengths(repo_dir):
    """Frame counts from the LeRobot meta -- the authority the sidecars must match.

    The first version of this script hard-coded insert_tube's 50 lengths. Reading them per task is
    what lets the same script serve every task, and it also makes a count mismatch impossible to
    miss: an episode that cannot be reconciled is reported and NOT written, rather than producing a
    sidecar whose causal windows are silently off by one.
    """
    p = os.path.join(repo_dir, "meta", "episodes.jsonl")
    if not os.path.isfile(p):
        raise SystemExit("no meta/episodes.jsonl under " + repo_dir)
    lens = {}
    with open(p) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                lens[int(d["episode_index"])] = int(d["length"])
    return lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dir of episode_N.hdf5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hw", type=int, default=128)
    ap.add_argument("--lengths-from", required=True, help="LeRobot repo dir with meta/")
    a = ap.parse_args()

    TARGET = episode_lengths(a.lengths_from)


    files = sorted(glob.glob(os.path.join(a.src, "*.hdf5")),
                   key=lambda p: int(re.findall(r"(\d+)", os.path.basename(p))[0]))
    print("%d hdf5 files, %d episodes in meta" % (len(files), len(TARGET)), flush=True)
    if len(files) != len(TARGET):
        raise SystemExit("expected %d episodes, found %d" % (len(TARGET), len(files)))

    for side in ("tac_left", "tac_right"):
        os.makedirs(os.path.join(a.out, side), exist_ok=True)

    report = []
    for i, f in enumerate(files):
        want = TARGET[i]
        with h5py.File(f, "r") as h:
            for side, key in (("tac_left", "left"), ("tac_right", "right")):
                # rgb_marker, NOT rgb: training stored the MARKER image (a 7x9 lattice of black
                # dots is visible in it), and the two are different modalities.
                ds = h["tactile/%s_tactile/rgb_marker" % key]
                # NO channel flip. imdecode returns BGR, but the sidecar that the validated
                # insert_tube run trained on stores exactly what imdecode gives -- verified by
                # reproducing it frame for frame (MAE 0.0000 with the flip removed, 30.04 with it).
                # Flipping to "correct" RGB here would put the encoder on the opposite convention
                # from the checkpoint that scored 97.96%.
                arr = np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
                                if isinstance(b, (bytes, bytearray, np.void, np.bytes_))
                                else np.asarray(b) for b in ds[:]])
                t = len(arr)
                small = np.stack([cv2.resize(fr, (a.hw, a.hw), interpolation=cv2.INTER_AREA)
                                  for fr in arr]).astype(np.uint8)
                if t < want:                                     # tail-pad, as the converter does
                    small = np.concatenate(
                        [small, np.repeat(small[-1:], want - t, axis=0)], axis=0)
                elif t > want:
                    small = small[:want]
                if len(small) != want:
                    raise SystemExit("ep%d %s: cannot reconcile %d -> %d" % (i, side, t, want))
                np.save(os.path.join(a.out, side, "episode_%06d.npy" % i), small)
        report.append({"ep": i, "src_len": int(t), "out_len": int(want)})
        if (i + 1) % 10 == 0:
            print("  %d/%d" % (i + 1, len(files)), flush=True)

    with open(os.path.join(a.out, "_gen.json"), "w") as fh:
        json.dump({"episodes": report, "hw": a.hw, "source": "hdf5_direct_no_mp4"}, fh, indent=2)
    print("OK -> " + a.out)


main()

"""Build all four 11_final_1 sidecars for one UniVTAC sim task, with the checks that matter."""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TAC_HW = 128
FIELD_SHAPE = (7, 18, 2)

# insert_tube reference values; new tasks are compared against these.
REF = {
    "scalar_dim": 2,
    "field_shape": FIELD_SHAPE,
    "tac_shape": (TAC_HW, TAC_HW, 3),
    "hist_dim": 8,
    "hist_range": (-1.2, 1.2),
}


def sh(cmd, **kw):
    print("  $ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.stdout:
        print("".join("    " + l + "\n" for l in r.stdout.strip().splitlines()[-8:]), end="")
    if r.returncode != 0:
        print(r.stderr.strip()[-1500:])
    return r


def episode_lengths(repo_dir):
    p = os.path.join(repo_dir, "meta", "episodes.jsonl")
    if not os.path.isfile(p):
        sys.exit("no meta/episodes.jsonl under " + repo_dir)
    lens = {}
    with open(p) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                lens[int(d["episode_index"])] = int(d["length"])
    return lens


def measure_k(scalar_gen, raw_dir, bias, venv):
    """Run --measure and read K_TRANS / K_CUM back out of its output."""
    cmd = [venv, "-u", scalar_gen, "--src-dir", raw_dir, "--measure"]
    if bias:
        cmd += ["--bias-npz", bias]
    r = sh(cmd)
    kt = kc = None
    for line in (r.stdout or "").splitlines():
        if "K_TRANS=" in line:
            kt = float(line.split("K_TRANS=")[1].split()[0])
        if "K_CUM=" in line:
            kc = float(line.split("K_CUM=")[1].split()[0])
    if kt is None or kc is None:
        sys.exit("could not read K_TRANS / K_CUM from --measure output; refusing to guess")
    return kt, kc


def patch_constants(feat_path, kt, kc, bias):
    """Rewrite the module constants. The field generator imports the same module, so patching here
    is what keeps the scalar and field sidecars on one definition.

    BIAS_NPZ is written even when bias is None. Generation constructs the featuriser with no
    arguments and therefore reads this constant; leaving it set while K was calibrated
    anchor-free would silently mix two references.
    """
    with open(feat_path, encoding="utf-8") as f:
        s = f.read()
    out = []
    for line in s.splitlines(True):
        if line.startswith("K_TRANS ="):
            out.append("K_TRANS = %.6f\n" % kt)
        elif line.startswith("K_CUM ="):
            out.append("K_CUM = %.6f\n" % kc)
        elif line.startswith("BIAS_NPZ ="):
            if bias is None:
                out.append("BIAS_NPZ = None\n")
            else:
                out.append('BIAS_NPZ = "' + bias + '"\n')
        else:
            out.append(line)
    with open(feat_path, "w", encoding="utf-8") as f:
        f.write("".join(out))


def check(name, ok, detail):
    print("  [%s] %-34s %s" % ("PASS" if ok else "FAIL", name, detail))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--lerobot-root", required=True)
    ap.add_argument("--bias", default=None,
                    help="bias npz; OMIT for tasks with no untouched frames "
                         "(insert_HDMI, grasp_classify, pull_out_key)")
    ap.add_argument("--norm-stats", default=None,
                    help="norm_stats.json for the proprio history; default: the repo's own assets")
    ap.add_argument("--venv", default=sys.executable)
    ap.add_argument("--convert-dir", default=HERE)
    ap.add_argument("--skip", default="", help="comma-separated: scalar,field,simtac,hist")
    a = ap.parse_args()

    skip = set(x.strip() for x in a.skip.split(",") if x.strip())
    raw_dir = os.path.join(a.raw_root, a.task)
    repo = os.path.join(a.lerobot_root, "univtac_%s_sim" % a.task)
    if not os.path.isdir(raw_dir):
        sys.exit("no raw dir " + raw_dir)
    if not os.path.isdir(repo):
        sys.exit("no lerobot repo " + repo)
    lens = episode_lengths(repo)
    print("task=%s  raw=%s  repo=%s  %d episodes" % (a.task, raw_dir, repo, len(lens)))
    print("bias=%s" % (a.bias or "NONE (cur - cur[0] anchor; undefined for this task)"))

    C = a.convert_dir
    feat = os.path.join(C, "marker_scalar_feat_08_1_sim_xsq.py")
    scalar_gen = os.path.join(C, "gen_marker_scalar_seq_08_1_sim_xsq.py")
    field_gen = os.path.join(C, "gen_marker_field_seq_10_1_sim_xsq.py")
    simtac_gen = os.path.join(C, "gen_simtac_seq_from_hdf5_xsq.py")
    hist_gen = os.path.join(C, "gen_proprio_hist_sim_xsq.py")

    # ---- 1) calibrate K per task, then patch the shared module -----------------------------
    if "scalar" not in skip:
        print("\n[1/4] calibrating K_TRANS / K_CUM on this task")
        kt, kc = measure_k(scalar_gen, raw_dir, a.bias, a.venv)
        print("  K_TRANS=%.6f  K_CUM=%.6f" % (kt, kc))
        patch_constants(feat, kt, kc, a.bias)

        print("\n[2/4] marker_scalar_seq")
        cmd = [a.venv, "-u", scalar_gen, "--src-dir", raw_dir,
               "--out", os.path.join(repo, "marker_scalar_seq")]
        if a.bias:
            cmd += ["--bias-npz", a.bias]
        if sh(cmd).returncode != 0:
            sys.exit("scalar generation failed")

    if "field" not in skip:
        print("\n[3/4] marker_field_seq")
        if sh([a.venv, "-u", field_gen, "--src-dir", raw_dir,
               "--out", os.path.join(repo, "marker_field_seq")]).returncode != 0:
            sys.exit("field generation failed")

    if "simtac" not in skip:
        print("\n[4/4] simtac_seq (straight from hdf5, no mp4)")
        if sh([a.venv, "-u", simtac_gen, "--src", raw_dir,
               "--out", os.path.join(repo, "simtac_seq"), "--hw", str(TAC_HW),
               "--lengths-from", repo]).returncode != 0:
            sys.exit("simtac generation failed")

    if "hist" not in skip:
        ns = a.norm_stats
        if ns is None:
            cands = []
            for root in (os.path.join(os.environ.get("OPENPI_ROOT", os.getcwd()), "assets"),):
                cands += [os.path.join(root, "univtac_%s_sim" % a.task)]
            for c in cands:
                hit = [os.path.join(dp, "norm_stats.json")
                       for dp, _, fns in os.walk(c) for fn in fns if fn == "norm_stats.json"]
                if hit:
                    ns = hit[0]
                    break
        if ns is None:
            sys.exit("no norm_stats.json found for %s; pass --norm-stats" % a.task)
        print("\n[5/5] proprio_hist  (norm stats: %s)" % ns)
        if sh([a.venv, "-u", hist_gen, "--repo", "univtac_%s_sim" % a.task,
               "--norm-stats", ns, "--out", os.path.join(repo, "proprio_hist"),
               "--root", a.lerobot_root]).returncode != 0:
            sys.exit("proprio_hist generation failed")


    print("\n=== verification ===")
    ok = True
    n = len(lens)

    for name, sub, want_shape in (
            ("marker_scalar_seq", "marker_scalar_seq", None),
            ("marker_field_seq", "marker_field_seq", FIELD_SHAPE),
            ("proprio_hist", "proprio_hist", None)):
        d = os.path.join(repo, sub)
        fs = sorted(f for f in os.listdir(d)) if os.path.isdir(d) else []
        npys = [f for f in fs if f.endswith(".npy")]
        ok &= check(name + " count", len(npys) == n, "%d / %d episodes" % (len(npys), n))
        if not npys:
            continue
        bad = []
        for ep, L in lens.items():
            p = os.path.join(d, "episode_%06d.npy" % ep)
            if not os.path.isfile(p):
                bad.append((ep, "missing"))
                continue
            arr = np.load(p, mmap_mode="r")
            if len(arr) != L:
                bad.append((ep, "%d vs %d" % (len(arr), L)))
            elif want_shape and tuple(arr.shape[1:]) != want_shape:
                bad.append((ep, str(arr.shape[1:])))
        ok &= check(name + " frames/shape", not bad, "all match" if not bad else str(bad[:3]))

    d = os.path.join(repo, "simtac_seq")
    for side in ("tac_left", "tac_right"):
        sd = os.path.join(d, side)
        npys = [f for f in os.listdir(sd) if f.endswith(".npy")] if os.path.isdir(sd) else []
        ok &= check("simtac %s count" % side, len(npys) == n, "%d / %d" % (len(npys), n))

    sp = os.path.join(repo, "marker_scalar_seq", "episode_000000.npy")
    if os.path.isfile(sp):
        pooled = np.concatenate([np.load(os.path.join(repo, "marker_scalar_seq",
                                                      "episode_%06d.npy" % e))
                                 for e in sorted(lens)])
        peaks_c = [np.load(os.path.join(repo, "marker_scalar_seq", "episode_%06d.npy" % e))[:, 1].max()
                   for e in sorted(lens)]
        peaks_t = [np.load(os.path.join(repo, "marker_scalar_seq", "episode_%06d.npy" % e))[:, 0].max()
                   for e in sorted(lens)]
        mc, mt = float(np.median(peaks_c)), float(np.median(peaks_t))
        # K is defined so the MEDIAN EPISODE PEAK lands at 1.0 (cumulative) and 0.83 (transient).
        # Checking the pooled p99 instead would fail on tasks with a few spiky episodes.
        ok &= check("median episode peak (cumu)", 0.8 < mc < 1.25, "%.3f  (target 1.0)" % mc)
        ok &= check("median episode peak (tran)", 0.6 < mt < 1.10, "%.3f  (target 0.83)" % mt)
        varying = sum(1 for e in sorted(lens)
                      if np.load(os.path.join(repo, "marker_scalar_seq",
                                              "episode_%06d.npy" % e))[:, 1].std() > 1e-3)
        ok &= check("cumulative varies per episode", varying == n, "%d / %d" % (varying, n))

    hp = os.path.join(repo, "proprio_hist", "episode_000000.npy")
    if os.path.isfile(hp):
        h = np.load(hp)
        lo, hi = REF["hist_range"]
        ok &= check("proprio_hist normalised", lo < h.min() and h.max() < hi,
                    "[%.3f, %.3f]" % (h.min(), h.max()))

    tp = os.path.join(repo, "simtac_seq", "tac_left", "episode_000000.npy")
    if os.path.isfile(tp):
        t = np.load(tp, mmap_mode="r")
        ok &= check("simtac shape/dtype", tuple(t.shape[1:]) == REF["tac_shape"]
                    and t.dtype == np.uint8, "%s %s" % (t.shape[1:], t.dtype))

    print("\nOVERALL: %s" % ("PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


main()

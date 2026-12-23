"""GuidedVTLA simulation implementation."""
from __future__ import annotations

import argparse
import collections
import importlib
import json
import logging
import pathlib
import sys

import flax.nnx as nnx
import numpy as np


import os
sys.path.insert(0, str(pathlib.Path(os.environ["OPENPI_ROOT"]) / "data_processing"))
import tactile_features as MF  # noqa: E402  the TRAINING featuriser, reused as-is

from openpi.policies import policy_config as _policy_config  # noqa: E402
from openpi.serving import websocket_policy_server  # noqa: E402
import openpi.models.model as _model  # noqa: E402


def _int_keys(x):
    """Restore integer indices on list-valued submodules (see patch_server_intkeys.py).

    _ResNet18 stores its four stages as Python lists; the checkpoint round-trip returns them keyed
    by '0'/'1' instead of 0/1, and the model's pytree will not accept that. Only list-derived nodes
    have all-decimal keys, so the rewrite cannot touch a real parameter name.
    """
    if not isinstance(x, dict):
        return x
    out = {k: _int_keys(v) for k, v in x.items()}
    if out and all(isinstance(k, str) and k.isdigit() for k in out):
        return {int(k): v for k, v in out.items()}
    return out


def _prune_none(x):
    """Drop None-valued entries so the two trees can be compared on real parameters only."""
    if isinstance(x, dict):
        return {k: _prune_none(v) for k, v in x.items() if v is not None}
    return x


def _fill_none(pure, params):
    """Rebuild the full structure: None where the model has None, restored values elsewhere.

    replace_by_pure_dict needs the model's complete shape, including the None placeholders that
    intersect_trees removed.
    """
    if not isinstance(pure, dict):
        return params
    out = {}
    for k, v in pure.items():
        if v is None:
            out[k] = None
        elif isinstance(v, dict):
            sub = params.get(k, {}) if isinstance(params, dict) else {}
            out[k] = _fill_none(v, sub)
        else:
            out[k] = params[k] if isinstance(params, dict) and k in params else v
    return out


def _load_fixed(self, params, *, remove_extra_params: bool = True):
    """BaseModelConfig.load with the string-index and None-placeholder mismatches handled.

    Replicated rather than wrapped: both problems occur between intersect_trees and the equality
    check inside the original, so there is no seam to wrap. The check itself is preserved.
    """
    import jax
    import orbax.checkpoint as ocp

    import openpi.shared.array_typing as _at

    params = _int_keys(params)
    model = nnx.eval_shape(self.create, jax.random.key(0))
    graphdef, state = nnx.split(model)
    pure = state.to_pure_dict()
    if remove_extra_params:
        params = ocp.transform_utils.intersect_trees(pure, params)
        params = _int_keys(params)   # intersect_trees re-stringifies integer keys
    _at.check_pytree_equality(expected=_prune_none(pure), got=_prune_none(params),
                              check_shapes=True, check_dtypes=False)
    state.replace_by_pure_dict(_fill_none(pure, params))
    return nnx.merge(graphdef, state)


_model.BaseModelConfig.load = _load_fixed

N_TAC = 5          # tactile RGB window the fast expert consumes
N_HIST = 8         # proprio history window the A2A flow source consumes
TAC_HW = 128       # what the sidecar stored; the pipeline upsizes to 224 and the model back down
AD = 8
ACTION_HORIZON = 50
SCALAR_LEN = 2 * ACTION_HORIZON

logger = logging.getLogger("guidedvtla")


def _resize(img: np.ndarray, hw: int) -> np.ndarray:
    import cv2
    a = np.asarray(img)
    if a.shape[0] == hw and a.shape[1] == hw:
        return a.astype(np.uint8)
    return cv2.resize(a, (hw, hw), interpolation=cv2.INTER_AREA).astype(np.uint8)


class WindowedSimPolicy:
    """Wraps a trained policy and rebuilds the causal windows the sidecars provided in training.

    Front-padding repeats the FIRST frame of the episode and ordering is oldest -> newest with the
    newest being the current frame -- matching ProprioHistInject and TacRGBSeqInject exactly.
    """

    def __init__(self, policy, q01, q99, *, use_hist: bool, use_tac_rgb: bool, tactile: bool):
        self._policy = policy
        self._q01 = np.asarray(q01, dtype=np.float64)[:AD]
        self._q99 = np.asarray(q99, dtype=np.float64)[:AD]
        self._use_hist = use_hist
        self._use_tac_rgb = use_tac_rgb
        self._feat = MF.MarkerScalarFeaturizer() if tactile else None
        self._hist: collections.deque = collections.deque(maxlen=N_HIST)
        self._tac_l: collections.deque = collections.deque(maxlen=N_TAC)
        self._tac_r: collections.deque = collections.deque(maxlen=N_TAC)
        self._n = 0
        self._warned_no_tac = False

    @property
    def metadata(self):
        return self._policy.metadata

    def _norm_state(self, s: np.ndarray) -> np.ndarray:
        return (s.astype(np.float64) - self._q01) / (self._q99 - self._q01 + 1e-6) * 2.0 - 1.0

    def reset(self):
        self._hist.clear()
        self._tac_l.clear()
        self._tac_r.clear()
        if self._feat is not None:
            self._feat.reset()
        self._n = 0
        logger.info("episode reset")

    @staticmethod
    def _window(buf: collections.deque, n: int) -> list:
        items = list(buf)
        if not items:
            raise ValueError("empty buffer")
        return [items[0]] * (n - len(items)) + items

    def _scalars(self, obs: dict) -> np.ndarray:
        """-> [transient, cumulative], via the TRAINING featuriser when markers are available."""
        if self._feat is not None and obs.get("markers") is not None:
            return np.asarray(self._feat.step(obs["markers"]), np.float32).reshape(-1)[:2]
        if obs.get("tactile") is not None:
            return np.asarray(obs["tactile"], np.float32).reshape(-1)[:2]
        if not self._warned_no_tac:
            logger.warning("!!! neither 'markers' nor 'tactile' in the request -> ZEROS. "
                           "T_pro is then constant, so the MoE routing and the contact gate are "
                           "constant too. Expected ONLY for a deliberately tactile-blind run.")
            self._warned_no_tac = True
        return np.zeros((2,), np.float32)

    def prepare(self, obs: dict) -> dict:
        if obs.get("reset"):
            self.reset()

        state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)[:AD]
        self._hist.append(self._norm_state(state).astype(np.float32))
        if self._use_tac_rgb:
            # Two supported input paths: client-assembled windows ('tac_win_l'/'tac_win_r',
            # consumed below) or server-side buffering of single frames. Only the absence of
            # BOTH is fatal.
            has_win = obs.get("tac_win_l") is not None and obs.get("tac_win_r") is not None
            has_frame = obs.get("tac_left") is not None and obs.get("tac_right") is not None
            if not has_win and not has_frame:
                raise ValueError(
                    "this arm's fast expert consumes the gel RGB images, but the request has no "
                    "'tac_left'/'tac_right'. Serving without them silently zeroes the fast "
                    "expert's input, which its zero-init residual head turns into an exact no-op.")
            if has_frame:
                self._tac_l.append(_resize(obs["tac_left"], TAC_HW))
                self._tac_r.append(_resize(obs["tac_right"], TAC_HW))
        self._n += 1

        # Row 0 is the current frame -- all these arms read. Rows 1.. are unused (they would be
        # future frames) and stay zero.
        scalar_seq = np.zeros((SCALAR_LEN,), dtype=np.float32)
        scalar_seq[:2] = np.clip(self._scalars(obs), [-1.0, 0.0], [1.0, 1.0])
        if self._n <= 3 or self._n % 100 == 0:
            logger.info("step=%d tactile=[%.4f, %.4f]", self._n, scalar_seq[0], scalar_seq[1])

        # The vision client names the wrist "cam_wrist"; training used "cam_left_wrist".
        # Dropping it instead would flip an image mask relative to training, silently.
        imgs = obs.get("images") or obs
        wrist = imgs.get("cam_left_wrist", imgs.get("cam_wrist"))
        if wrist is None:
            raise ValueError("no wrist image (cam_left_wrist / cam_wrist); these arms were "
                             "trained on two cameras and serving with one is an OOD gap.")
        data = {
            "images": {
                "cam_high": np.asarray(imgs["cam_high"]),
                "cam_left_wrist": np.asarray(wrist),
            },
            "state": state,
            "flow_scalar_seq": scalar_seq,
        }
        if self._use_tac_rgb:
            wl, wr = obs.get("tac_win_l"), obs.get("tac_win_r")
            if wl is not None and wr is not None:      # client-assembled: sampled per SIM step
                wl = [_resize(f, TAC_HW) for f in np.asarray(wl)]
                wr = [_resize(f, TAC_HW) for f in np.asarray(wr)]
            else:                                       # fallback: per-REQUEST, execute_steps=1 only
                wl = self._window(self._tac_l, N_TAC)
                wr = self._window(self._tac_r, N_TAC)
            for i, (l, r) in enumerate(zip(wl, wr, strict=True)):
                data["tac_l_%d" % i] = l
                data["tac_r_%d" % i] = r
        if self._use_hist:
            raw = obs.get("proprio_hist_raw")
            if raw is not None:
                # RAW on the wire, normalised HERE, so the norm stats stay with the checkpoint
                # and the client never has to hold a copy that could drift out of date.
                hist = [self._norm_state(np.asarray(f, np.float32)[:AD]).astype(np.float32)
                        for f in np.asarray(raw)]
            else:
                hist = self._window(self._hist, N_HIST)
            data["proprio_hist"] = np.concatenate(hist, axis=-1).astype(np.float32)
        if obs.get("prompt") is not None:
            data["prompt"] = obs["prompt"]
        return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="model_config", choices=["model_config"])
    ap.add_argument("--sigma", type=float, default=None, help="src_sigma, for the A2A arms")
    ap.add_argument("--task", required=True,
                    help="task name, for the multi-task factory config module")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--port", type=int, default=9030)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--num-steps", type=int, default=10, help="flow integration steps")
    ap.add_argument("--no-tactile", action="store_true",
                    help="ablation: ignore markers entirely and feed zero scalars")
    ap.add_argument("--norm-stats", default=None,
                    help="norm_stats.json for the proprio-history normalisation; defaults to the "
                         "checkpoint's own assets, which is what training used")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import model_config as mod
    meta = json.loads((pathlib.Path(os.environ['OPENPI_ROOT']) / 'configs/tasks.json').read_text())[a.task]
    MF.K_TRANS, MF.K_CUM = meta['K_TRANS'], meta['K_CUM']
    MF.BIAS_NPZ = str(pathlib.Path(os.environ['OPENPI_ROOT']) / meta['bias_npz']) if meta['bias_npz'] else None
    if MF.BIAS_NPZ and not pathlib.Path(MF.BIAS_NPZ).exists():
        MF.BIAS_NPZ = str(pathlib.Path(__file__).resolve().parent / pathlib.Path(MF.BIAS_NPZ).name)
        assert pathlib.Path(MF.BIAS_NPZ).exists()
    # Three shapes of make_config live under openpi.training: the single-task configs take no
    # argument, the A2A arms take src_sigma, and the multi-task factory takes a task name.
    if a.task is not None:
        cfg = mod.make_config(a.task)
    elif a.sigma is not None:
        cfg = mod.make_config(a.sigma)
    else:
        cfg = mod.make_config()
    use_hist = hasattr(cfg.model, "n_hist")
    use_tac_rgb = hasattr(cfg.model, "tac_hw")
    logger.info("config=%s  history_source=%s  tactile_rgb=%s  num_steps=%d",
                cfg.name, use_hist, use_tac_rgb, a.num_steps)

    ckpt = pathlib.Path(a.checkpoint)
    policy = _policy_config.create_trained_policy(
        cfg, ckpt, sample_kwargs={"num_steps": a.num_steps})

    ns_path = a.norm_stats
    if ns_path is None:
        dcfg = cfg.data.create(cfg.assets_dirs, cfg.model)
        ns_path = str(ckpt / "assets" / dcfg.asset_id / "norm_stats.json")
    with open(ns_path) as f:
        st = json.load(f)["norm_stats"]["state"]
    logger.info("proprio-history norm stats: %s", ns_path)
    logger.info("tactile featuriser: K_TRANS=%s K_CUM=%s bias=%s",
                MF.K_TRANS, MF.K_CUM, MF.BIAS_NPZ)

    from slow_fast import ChunkSampler, SlowFastPolicy

    windows = WindowedSimPolicy(policy, st["q01"], st["q99"], use_hist=use_hist,
                                use_tac_rgb=use_tac_rgb, tactile=not a.no_tactile)
    wrapped = SlowFastPolicy(a.task, windows.prepare, ChunkSampler(policy))
    metadata = dict(policy.metadata, slow_fast_task=a.task)
    logger.info("serving on %s:%d", a.host, a.port)
    websocket_policy_server.WebsocketPolicyServer(
        policy=wrapped, host=a.host, port=a.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()

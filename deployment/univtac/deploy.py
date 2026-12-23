"""GuidedVTLA simulation implementation."""
import collections
import json
import uuid

import numpy as np
import torch

from .policy_client import Policy as _VisionPolicy, _to_numpy

LEFT_KEYS = ("left_tactile", "left_gsmini")
RIGHT_KEYS = ("right_tactile", "right_gsmini")


def _sensor(tac: dict, keys, field: str) -> np.ndarray:
    for k in keys:
        if k in tac and field in tac[k]:
            return np.ascontiguousarray(_to_numpy(tac[k][field], dtype=None))
    raise KeyError(
        f"no '{field}' for sensors {keys}; tactile keys present: {list(tac)}. "
        f"The task_config must request tactile: ['rgb_marker', 'marker', ...].")


def _to_hwc_uint8(x) -> np.ndarray:
    a = np.asarray(x)
    if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[-1] not in (1, 3):
        a = np.transpose(a, (1, 2, 0))            # CHW -> HWC
    if a.dtype != np.uint8:
        a = (np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8) if a.max() <= 1.0 \
            else np.clip(a, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a[..., :3])


class Policy(_VisionPolicy):
    def __init__(self, args):
        args = dict(args)
        # Training used cam_high + cam_left_wrist; serving with one camera flips an image mask.
        args.setdefault("send_wrist", True)
        super().__init__(args)
        self.period = int(args["fast_steps"])
        if self.execute_steps not in (16, 40) or self.period != 4:
            raise ValueError("Expected 16/4 or 40/4")
        if self.client.server_metadata.get("slow_fast_task") != self.task_name:
            raise ValueError("Use the same GuidedVTLA release and task on both machines")

        if not self.send_wrist:
            raise ValueError("send_wrist must be true: these arms were trained on "
                             "cam_high + cam_left_wrist.")

        self.use_tactile = bool(args.get("use_tactile", True))
        self.n_tac = int(args.get("n_tac", 5))
        self.n_hist = int(args.get("n_hist", 8))
        self.tac_hw = int(args.get("tac_hw", 128))

        if not self.use_tactile or (self.n_tac, self.n_hist, self.tac_hw) != (5, 8, 128):
            raise ValueError("Expected five 128px tactile frames and eight joint states")
        self._feat = None
        if self.use_tactile:
            # The featuriser sits next to this file; eval_policy runs from the repo root, so
            # its directory is not on sys.path and a bare import would fail.
            import os, sys
            _d = os.path.dirname(os.path.abspath(__file__))
            if _d not in sys.path:
                sys.path.insert(0, _d)
            from . import tactile_features as MF
            # The reference must match what the sidecars were CONVERTED with; there is no safe
            # default. anchor_free: true -> cur - cur[0] (tasks with no calibratable bias);
            # bias_npz -> the absolute cur - init - bias reference.
            anchor_free = bool(args.get("anchor_free", False))
            bias = args.get("bias_npz")
            if anchor_free and bias:
                raise ValueError("deploy config sets BOTH anchor_free and bias_npz; pick one -- "
                                 "they are different tactile references and mixing them silently "
                                 "offsets T_pro")
            if not anchor_free and not bias:
                raise ValueError("deploy config gives neither bias_npz nor anchor_free. The "
                                 "tactile reference has to match the one used when the sidecars "
                                 "were converted, and guessing it produces a policy that runs "
                                 "normally against the wrong zero.")
            self._feat = MF.MarkerScalarFeaturizer(bias_npz=None if anchor_free else bias, k_trans=float(args["k_trans"]), k_cum=float(args["k_cum"]))
            print("GuidedVTLA: tactile reference = %s"
                  % ("anchor-free (cur - cur[0])" if anchor_free else bias))
            print(f"GuidedVTLA: featuriser bias={bias} "
                  f"K_TRANS={self._feat.k_trans} K_CUM={self._feat.k_cum}")

        self._tac_l = collections.deque(maxlen=self.n_tac)
        self._tac_r = collections.deque(maxlen=self.n_tac)
        self._hist = collections.deque(maxlen=self.n_hist)
        self._scalars = np.zeros((2,), np.float32)
        self._pending_reset = True          # -> tell the server
        self._need_feat_reset = True        # -> reset the featuriser, once, before its first step
        self._logged = False
        print(f"GuidedVTLA: use_tactile={self.use_tactile} "
              f"execute_steps={self.execute_steps} fast_steps={self.period} n_tac={self.n_tac} n_hist={self.n_hist} "
              f"tac_hw={self.tac_hw} prompt={self.prompt!r} -> {self.host}:{self.port}")


    def _resize(self, img: np.ndarray) -> np.ndarray:
        import cv2
        a = _to_hwc_uint8(img)
        if a.shape[0] == self.tac_hw and a.shape[1] == self.tac_hw:
            return a
        return cv2.resize(a, (self.tac_hw, self.tac_hw),
                          interpolation=cv2.INTER_AREA).astype(np.uint8)

    @staticmethod
    def _window(buf: collections.deque, n: int) -> np.ndarray:
        """Oldest -> newest, front-padded by repeating the oldest entry held.

        Matches ProprioHistInject / TacRGBSeqInject, which clamp the index at 0 and therefore
        repeat frame 0 at the start of an episode.
        """
        items = list(buf)
        return np.stack([items[0]] * (n - len(items)) + items)

    def _push(self, observation) -> None:
        """Advance every window by one SIM step. Called from eval(), i.e. on every step."""
        state = _to_numpy(observation["embodiment"]["joint"][:8], dtype=np.float32)
        self._hist.append(np.ascontiguousarray(state))

        if not self.use_tactile:
            return
        tac = observation.get("tactile") or {}
        if self._need_feat_reset:
            self._feat.reset()
            self._need_feat_reset = False
        markers = {"left": _sensor(tac, LEFT_KEYS, "marker").astype(np.float32),
                   "right": _sensor(tac, RIGHT_KEYS, "marker").astype(np.float32)}
        self._scalars = np.asarray(self._feat.step(markers), np.float32).reshape(-1)[:2]

        self._tac_l.append(self._resize(_sensor(tac, LEFT_KEYS, "rgb_marker")))
        self._tac_r.append(self._resize(_sensor(tac, RIGHT_KEYS, "rgb_marker")))

        if not self._logged:
            self._logged = True
            print(f"GuidedVTLA: markers left={markers['left'].shape} "
                  f"gel={self._tac_l[-1].shape} scalars={self._scalars} "
                  f"(gel is rgb_marker, RGB, {self.tac_hw}px INTER_AREA)")


    def encode_obs(self, observation):
        ex = super().encode_obs(observation)      # state + images + prompt
        if self.use_tactile:
            if not self._tac_l:
                raise RuntimeError("encode_obs before any _push: the window is empty. eval() must "
                                   "push every sim step BEFORE the base class may request.")
            ex["tactile"] = np.ascontiguousarray(self._scalars)
            ex["tac_win_l"] = self._window(self._tac_l, self.n_tac)
            ex["tac_win_r"] = self._window(self._tac_r, self.n_tac)
        ex["proprio_hist_raw"] = self._window(self._hist, self.n_hist).astype(np.float32)
        if self._pending_reset:
            ex["reset"] = True
            self._pending_reset = False
        return ex

    def reset(self):
        super().reset()
        self.session = uuid.uuid4().hex
        self.step = 0
        self.plans = self.updates = 0
        self._tac_l.clear()
        self._tac_r.clear()
        self._hist.clear()
        self._scalars = np.zeros((2,), np.float32)
        self._pending_reset = True
        self._need_feat_reset = True
        self._logged = False

    def eval(self, task, observation):
        k = self.step
        if task.take_action_cnt != k:
            raise RuntimeError("Simulator and policy action counters disagree")
        if k == 0:
            self.initial_steps = int(task.step_count)
            self.initial_plan_ok = bool(task.plan_success)
        self._push(observation)
        cursor = k % self.execute_steps
        if k % self.period == 0:
            request = self.encode_obs(observation)
            if cursor:
                del request["images"]
            request["schedule"] = [
                self.session, self.task_name, int(task.cfg.seed), k, self.execute_steps, self.period
            ]
            reply = self.client.infer(request)
            if (reply["session"], reply["step"], reply["replan"]) != (self.session, k, cursor == 0):
                raise RuntimeError("Mismatched policy response")
            self._cached_actions = np.asarray(reply["actions"], dtype=np.float32)
            if self._cached_actions.shape != (50, 8) or not np.isfinite(self._cached_actions).all():
                raise ValueError("Invalid action chunk")
            self.plans += int(cursor == 0)
            self.updates += 1

        action = torch.as_tensor(self._cached_actions[cursor].copy(), device=task.device, dtype=torch.float32)
        task.take_action(action, action_type="qpos", force=self.force)
        self.step += 1

    def finish_episode(self, task, seed, result):
        advanced = int(task.step_count) - self.initial_steps
        row = dict(task=self.task_name, seed=seed, result=result, slow_steps=self.execute_steps,
                   fast_steps=self.period, actions=self.step, slow_calls=self.plans, fast_calls=self.updates,
                   initial_plan_ok=self.initial_plan_ok, physics_steps=advanced,
                   needs_review=not self.initial_plan_ok or advanced <= 0)
        with (task.save_root / "episodes.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        if row["needs_review"]:
            print(f"Check initialization and video for seed {seed}", flush=True)

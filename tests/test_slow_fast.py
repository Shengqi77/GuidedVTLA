"""CPU-only protocol tests. No simulator, checkpoint or network required."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from guidedvtla.slow_fast import SlowFastPolicy


ROOT = Path(__file__).resolve().parents[1]


def test_install(tmp_path):
    (tmp_path / "envs").mkdir()
    (tmp_path / "envs/_base_task.py").touch()
    install = [sys.executable, "-B", str(ROOT / "scripts/install_univtac.py"),
               "--univtac-root", str(tmp_path), "--host", "127.0.0.1"]
    subprocess.run(install, check=True)
    adapter = tmp_path / "policy/guidedvtla"
    tasks = json.loads((ROOT / "configs/tasks.json").read_text())
    for task, meta in tasks.items():
        cfg = yaml.safe_load((adapter / f"{task}.yml").read_text())
        expected = 16 if task in {"grasp_classify", "insert_HDMI", "insert_hole"} else 40
        assert cfg["execute_steps"] == meta["execute_steps"] == expected
        assert cfg["fast_steps"] == meta["fast_steps"] == 4
        assert cfg["policy_name"] == "guidedvtla.deploy"
        assert yaml.safe_load((adapter / f"task_config_{task}.yml").read_text())["step_lim"] == meta["step_limit"]
        if cfg["bias_npz"]:
            assert Path(cfg["bias_npz"]).read_bytes() == (ROOT / meta["bias_npz"]).read_bytes()
    assert subprocess.run(install, capture_output=True).returncode != 0


@pytest.mark.parametrize("stride", [16, 40])
def test_schedule(monkeypatch, tmp_path, stride):
    requests = []
    commands = []

    def sample(obs, replan):
        step = obs["schedule"][3]
        assert replan == (step % stride == 0)
        assert obs["images"]["cam_high"] == step - step % stride
        assert obs["tac_win_l"][-1, 0, 0, 0] == step
        requests.append(step)
        return np.repeat((np.arange(50) + step * 100)[:, None], 8, axis=1)

    server = SlowFastPolicy("insert_hole", lambda obs: obs, sample)

    def infer(obs):
        reply = server.infer(obs)
        assert server.infer(obs) is reply
        return reply

    class Parent:
        def __init__(self, args):
            self.send_wrist = True
            self.prompt = self.host = self.port = "mock"
            self.task_name = "insert_hole"
            self.execute_steps = stride
            self.force = True
            self.client = SimpleNamespace(server_metadata={"slow_fast_task": self.task_name}, infer=infer)

        def reset(self):
            self.pushed = []

        def _push(self, observation):
            self.pushed.append(observation)

        def encode_obs(self, k):
            win = np.full((5, 128, 128, 3), k, dtype=np.uint8)
            return dict(images={"cam_high": k}, tac_win_l=win, tac_win_r=win, reset=k == 0,
                        tactile=[-0.2, 0.7], proprio_hist_raw=np.zeros((8, 8)))

    monkeypatch.setitem(sys.modules, "deployment.univtac.policy_client",
                        SimpleNamespace(Policy=Parent, _to_numpy=np.asarray))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(as_tensor=lambda x, **kw: x, float32=np.float32))
    name = "deployment.univtac.deploy"
    monkeypatch.delitem(sys.modules, name, raising=False)
    client = importlib.import_module(name).Policy
    monkeypatch.setattr(client, "_push", Parent._push)
    monkeypatch.setattr(client, "encode_obs", Parent.encode_obs)
    policy = client({"fast_steps": 4, "anchor_free": True, "k_trans": 1, "k_cum": 1})
    sys.modules.pop(name)
    task = SimpleNamespace(cfg=SimpleNamespace(seed=1000000), device="cpu", plan_success=True, save_root=tmp_path,
                           take_action=lambda a, **kw: commands.append(a[0]))
    for _ in range(2):
        policy.reset()
        for k in range(81):
            task.take_action_cnt = task.step_count = k
            policy.eval(task, k)
        policy.finish_episode(task, task.cfg.seed, "failed")
        assert policy.pushed == list(range(81))
        assert policy.plans == 81 // stride + 1 and policy.updates == 21
        assert commands[-81:] == [(k - k % 4) * 100 + k % stride for k in range(81)]
    assert requests == list(range(0, 81, 4)) * 2
    assert len((tmp_path / "episodes.jsonl").read_text().splitlines()) == 2
    with pytest.raises(ValueError, match="Out-of-order"):
        server.infer(dict(schedule=[policy.session, "insert_hole", 1000000, 88, stride, 4]))

import functools
import json
import logging
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from websockets.sync.client import connect

from .._base_policy import BasePolicy

try:
    import msgpack
except ImportError as exc:
    raise ImportError(
        "UniVTAC OpenPI deployment requires msgpack in the UniVTAC env. "
        "Install once with: /path/to/project-data -m pip install msgpack"
    ) from exc


DEFAULT_PROMPT = "Insert the HDMI plug into the port"


def _pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")

    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }

    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }

    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])

    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])

    return obj


_MsgpackPacker = functools.partial(msgpack.Packer, default=_pack_array)
_msgpack_unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)


class OpenPIWebsocketClientXSQ:
    def __init__(
        self,
        host: str,
        port: int,
        *,
        connect_timeout_s: float = 0.0,
        retry_sleep_s: float = 5.0,
    ):
        self.host = host
        self.port = int(port)
        self.uri = host if host.startswith("ws") else f"ws://{host}:{self.port}"
        self.connect_timeout_s = float(connect_timeout_s)
        self.retry_sleep_s = float(retry_sleep_s)
        self._packer = _MsgpackPacker()
        self._ws = None
        self._server_metadata = None
        self._connect()

    @property
    def server_metadata(self) -> dict[str, Any]:
        return self._server_metadata or {}

    def _connect(self) -> None:
        deadline = None if self.connect_timeout_s <= 0 else time.monotonic() + self.connect_timeout_s
        while True:
            try:
                logging.info("Connecting to OpenPI server at %s", self.uri)
                self._ws = connect(self.uri, compression=None, max_size=None)
                self._server_metadata = _msgpack_unpackb(self._ws.recv())
                logging.info("OpenPI server metadata: %s", self._server_metadata)
                return
            except Exception as exc:
                if deadline is not None and time.monotonic() > deadline:
                    raise RuntimeError(f"Timed out connecting to OpenPI server at {self.uri}") from exc
                logging.warning("Waiting for OpenPI server at %s: %s", self.uri, exc)
                time.sleep(self.retry_sleep_s)

    def infer(self, obs: dict) -> dict:
        if self._ws is None:
            self._connect()
        try:
            self._ws.send(self._packer.pack(obs))
            response = self._ws.recv()
            if isinstance(response, str):
                raise RuntimeError(f"OpenPI server error:\n{response}")
            return _msgpack_unpackb(response)
        except Exception:
            logging.exception("OpenPI websocket inference failed; reconnecting once")
            self.close()
            self._connect()
            self._ws.send(self._packer.pack(obs))
            response = self._ws.recv()
            if isinstance(response, str):
                raise RuntimeError(f"OpenPI server error:\n{response}")
            return _msgpack_unpackb(response)

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
        self._ws = None

    def reset(self) -> None:
        pass


def _to_numpy(value, *, dtype=None) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def _to_hwc_uint8_image(value) -> np.ndarray:
    img = _to_numpy(value)
    if img.ndim != 3:
        raise ValueError(f"Expected image with 3 dims, got {img.shape}")
    if img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
        img = np.transpose(img, (1, 2, 0))
    if np.issubdtype(img.dtype, np.floating):
        img = np.clip(img, 0.0, 1.0) * 255.0
    return np.ascontiguousarray(img.astype(np.uint8, copy=False))


class Policy(BasePolicy):
    def __init__(self, args):
        super().__init__(args)
        self.task_name = args["task_name"]
        self.host = args.get("host", "127.0.0.1")
        self.port = int(args.get("port", 8000))
        self.prompt = args.get("prompt", DEFAULT_PROMPT)
        self.execute_steps = int(args.get("execute_steps", 10))
        self.send_wrist = bool(args.get("send_wrist", False))
        self.force = bool(args.get("force", True))
        self.save_debug_every = int(args.get("save_debug_every", 0))
        self._request_count = 0
        self._cached_actions = None
        self._cached_pos = 0

        with open(Path(__file__).parent.parent / "task_settings.json", "r") as f:
            task_settings = json.load(f)
        self.camera_type = args.get("camera_type") or task_settings.get(self.task_name, {}).get("camera_type", "head")

        self.client = OpenPIWebsocketClientXSQ(
            self.host,
            self.port,
            connect_timeout_s=float(args.get("connect_timeout_s", 0)),
            retry_sleep_s=float(args.get("retry_sleep_s", 5)),
        )
        print(
            f"OpenPI UniVTAC policy connected to {self.host}:{self.port}; "
            f"task={self.task_name}, camera_type={self.camera_type}, execute_steps={self.execute_steps}"
        )

    def encode_obs(self, observation):
        state = _to_numpy(observation["embodiment"]["joint"][:8], dtype=np.float32)
        if state.shape != (8,):
            raise ValueError(f"Expected 8D UniVTAC joint state, got {state.shape}")

        if self.camera_type == "all":
            cam_high = _to_hwc_uint8_image(observation["observation"]["head"]["rgb"])
        else:
            cam_high = _to_hwc_uint8_image(observation["observation"][self.camera_type]["rgb"])

        images = {"cam_high": cam_high}
        if self.send_wrist and "wrist" in observation["observation"]:
            images["cam_wrist"] = _to_hwc_uint8_image(observation["observation"]["wrist"]["rgb"])

        return {
            "state": np.ascontiguousarray(state),
            "images": images,
            "prompt": self.prompt,
        }

    def _need_new_chunk(self) -> bool:
        if self._cached_actions is None:
            return True
        max_steps = min(self.execute_steps, len(self._cached_actions))
        return self._cached_pos >= max_steps

    def _request_chunk(self, observation) -> None:
        obs = self.encode_obs(observation)
        result = self.client.infer(obs)
        actions = np.asarray(result["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 8:
            raise ValueError(f"Expected OpenPI actions shape (N, 8), got {actions.shape}")
        self._cached_actions = actions
        self._cached_pos = 0
        self._request_count += 1

        timing = result.get("server_timing", {})
        policy_timing = result.get("policy_timing", {})
        print(
            f"OpenPI chunk {self._request_count}: actions={actions.shape}, "
            f"server={timing}, policy={policy_timing}"
        )

    def eval(self, task, observation):
        if self._need_new_chunk():
            self._request_chunk(observation)

        action = np.array(self._cached_actions[self._cached_pos], dtype=np.float32, copy=True)
        self._cached_pos += 1

        action_tensor = torch.as_tensor(action, dtype=torch.float32, device=task.device)
        task.take_action(action_tensor, action_type="qpos", force=self.force)

    def reset(self):
        self._cached_actions = None
        self._cached_pos = 0
        self._request_count = 0
        if hasattr(self.client, "reset"):
            self.client.reset()

    def close(self):
        if hasattr(self, "client"):
            self.client.close()

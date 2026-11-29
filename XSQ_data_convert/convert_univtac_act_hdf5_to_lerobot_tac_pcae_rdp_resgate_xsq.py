"""."""

from __future__ import annotations

import dataclasses
from pathlib import Path
import re
import shutil
from typing import Literal

import h5py
from lerobot.common.constants import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import torch
import tqdm
import tyro


UNIVTAC_JOINT_NAMES = [
    "joint_0",
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "gripper",
]

TACTILE_LEFT_CAMERA = "tac_left"
TACTILE_RIGHT_CAMERA = "tac_right"
TACTILE_SEQUENCE_CAMERA = "cam_tactile"
TACTILE_ROUTE_CAMERAS = ("cam_tactile_current", "cam_tactile_prev", "cam_tactile_initial")
TACTILE_OUTPUT_CAMERAS = (TACTILE_SEQUENCE_CAMERA, *TACTILE_ROUTE_CAMERAS)
TactileSource = Literal["concat_tb", "concat_lr", "left", "right", "mean"]


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = True
    tolerance_s: float = 0.0001
    image_writer_processes: int = 10
    image_writer_threads: int = 5
    video_backend: str | None = None


DEFAULT_DATASET_CONFIG = DatasetConfig()


def _episode_index(path: Path) -> int:
    match = re.fullmatch(r"episode_(\d+)", path.stem)
    if match is None:
        raise ValueError(f"Unexpected episode filename: {path.name}")
    return int(match.group(1))


def get_hdf5_files(raw_dir: Path) -> list[Path]:
    hdf5_files = sorted(raw_dir.glob("episode_*.hdf5"), key=_episode_index)
    if not hdf5_files:
        raise FileNotFoundError(f"No episode_*.hdf5 files found in {raw_dir}")
    return hdf5_files


def _decode_first_image(ep: h5py.File, camera: str) -> np.ndarray:
    image_dataset = ep[f"/observations/images/{camera}"]
    if image_dataset.ndim == 4:
        return image_dataset[0]

    import cv2

    return cv2.cvtColor(cv2.imdecode(image_dataset[0], 1), cv2.COLOR_BGR2RGB)


def get_vector_dim(hdf5_files: list[Path], key: str) -> int:
    with h5py.File(hdf5_files[0], "r") as ep:
        return int(ep[key].shape[1])


def get_image_shape(hdf5_files: list[Path], camera: str) -> tuple[int, int, int]:
    with h5py.File(hdf5_files[0], "r") as ep:
        image = _decode_first_image(ep, camera)
    return _shape_chw(image, camera)


def get_tactile_image_shape(hdf5_files: list[Path], tactile_source: TactileSource) -> tuple[int, int, int]:
    with h5py.File(hdf5_files[0], "r") as ep:
        left = _decode_first_image(ep, TACTILE_LEFT_CAMERA)
        right = _decode_first_image(ep, TACTILE_RIGHT_CAMERA)
    tactile = combine_tactile_frames(left[None, ...], right[None, ...], tactile_source)[0]
    return _shape_chw(tactile, f"{TACTILE_LEFT_CAMERA}+{TACTILE_RIGHT_CAMERA}")


def _shape_chw(image: np.ndarray, name: str) -> tuple[int, int, int]:
    if image.ndim != 3:
        raise ValueError(f"Expected image {name!r} with 3 dims HWC, got shape {image.shape}")
    height, width, channels = image.shape
    return channels, height, width


def validate_episode(ep_path: Path, camera: str, *, state_dim: int, action_dim: int) -> None:
    with h5py.File(ep_path, "r") as ep:
        required_keys = [
            "/observations/qpos",
            "/action",
            f"/observations/images/{camera}",
            f"/observations/images/{TACTILE_LEFT_CAMERA}",
            f"/observations/images/{TACTILE_RIGHT_CAMERA}",
        ]
        missing = [key for key in required_keys if key not in ep]
        if missing:
            raise KeyError(f"Episode {ep_path} is missing required keys: {missing}")

        expected_len = ep["/observations/qpos"].shape[0]
        length_keys = [
            "/observations/qpos",
            "/action",
            f"/observations/images/{camera}",
            f"/observations/images/{TACTILE_LEFT_CAMERA}",
            f"/observations/images/{TACTILE_RIGHT_CAMERA}",
        ]
        mismatches = [f"{key}: {ep[key].shape[0]}" for key in length_keys if ep[key].shape[0] != expected_len]
        if mismatches:
            raise ValueError(f"Episode {ep_path} has inconsistent lengths; expected {expected_len}, got {mismatches}")

        if ep["/observations/qpos"].shape[1] != state_dim:
            raise ValueError(f"Expected state dim {state_dim}, got {ep['/observations/qpos'].shape[1]} in {ep_path}")
        if ep["/action"].shape[1] != action_dim:
            raise ValueError(f"Expected action dim {action_dim}, got {ep['/action'].shape[1]} in {ep_path}")


def create_empty_dataset(
    repo_id: str,
    root: Path | None,
    camera: str,
    rgb_image_shape: tuple[int, int, int],
    tactile_image_shape: tuple[int, int, int],
    mode: Literal["video", "image"] = "image",
    *,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> LeRobotDataset:
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(UNIVTAC_JOINT_NAMES),),
            "names": [UNIVTAC_JOINT_NAMES],
        },
        "action": {
            "dtype": "float32",
            "shape": (len(UNIVTAC_JOINT_NAMES),),
            "names": [UNIVTAC_JOINT_NAMES],
        },
        f"observation.images.{camera}": {
            "dtype": mode,
            "shape": rgb_image_shape,
            "names": ["channels", "height", "width"],
        },
    }

    for tactile_camera in TACTILE_OUTPUT_CAMERAS:
        features[f"observation.images.{tactile_camera}"] = {
            "dtype": mode,
            "shape": tactile_image_shape,
            "names": ["channels", "height", "width"],
        }

    dataset_root = Path(root) if root is not None else HF_LEROBOT_HOME
    dataset_path = dataset_root / repo_id
    if dataset_path.exists():
        shutil.rmtree(dataset_path)

    return LeRobotDataset.create(
        repo_id=repo_id,
        root=dataset_path,
        fps=50,
        robot_type="univtac_franka",
        features=features,
        use_videos=dataset_config.use_videos,
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )


def load_images(ep: h5py.File, camera: str) -> np.ndarray:
    image_dataset = ep[f"/observations/images/{camera}"]
    if image_dataset.ndim == 4:
        return image_dataset[:]

    import cv2

    imgs = []
    for data in image_dataset:
        imgs.append(cv2.cvtColor(cv2.imdecode(data, 1), cv2.COLOR_BGR2RGB))
    return np.asarray(imgs)


def combine_tactile_frames(left: np.ndarray, right: np.ndarray, tactile_source: TactileSource) -> np.ndarray:
    if left.shape != right.shape:
        raise ValueError(f"Expected left/right tactile shapes to match, got {left.shape} and {right.shape}")
    if left.ndim != 4:
        raise ValueError(f"Expected tactile frames as THWC, got {left.shape}")

    if tactile_source == "left":
        return left
    if tactile_source == "right":
        return right
    if tactile_source == "mean":
        return np.round((left.astype(np.float32) + right.astype(np.float32)) * 0.5).astype(np.uint8)
    if tactile_source == "concat_lr":
        return np.concatenate([left, right], axis=2)
    if tactile_source == "concat_tb":
        return np.concatenate([left, right], axis=1)
    raise ValueError(f"Unsupported tactile_source: {tactile_source}")


def load_episode(
    ep_path: Path,
    camera: str,
    tactile_source: TactileSource,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
    with h5py.File(ep_path, "r") as ep:
        state = torch.from_numpy(ep["/observations/qpos"][:].astype(np.float32))
        action = torch.from_numpy(ep["/action"][:].astype(np.float32))
        rgb_images = load_images(ep, camera)
        tactile_left = load_images(ep, TACTILE_LEFT_CAMERA)
        tactile_right = load_images(ep, TACTILE_RIGHT_CAMERA)

    tactile_images = combine_tactile_frames(tactile_left, tactile_right, tactile_source)
    return rgb_images, tactile_images, state, action


def populate_dataset(
    dataset: LeRobotDataset,
    hdf5_files: list[Path],
    camera: str,
    tactile_source: TactileSource,
    task: str,
    episodes: list[int] | None = None,
) -> LeRobotDataset:
    if episodes is None:
        episodes = list(range(len(hdf5_files)))

    for ep_idx in tqdm.tqdm(episodes, desc="Converting UniVTAC tactile episodes"):
        ep_path = hdf5_files[ep_idx]
        validate_episode(ep_path, camera, state_dim=8, action_dim=8)
        rgb_images, tactile_images, state, action = load_episode(ep_path, camera, tactile_source)

        for i in range(state.shape[0]):
            dataset.add_frame(
                {
                    "observation.state": state[i],
                    "action": action[i],
                    f"observation.images.{camera}": rgb_images[i],
                    "observation.images.cam_tactile": tactile_images[i],
                    "observation.images.cam_tactile_current": tactile_images[i],
                    "observation.images.cam_tactile_prev": tactile_images[max(i - 1, 0)],
                    "observation.images.cam_tactile_initial": tactile_images[0],
                    "task": task,
                }
            )

        dataset.save_episode()

    return dataset


def port_univtac_tac_pcae_rdp_resgate(
    raw_dir: Path,
    repo_id: str,
    task: str,
    *,
    root: Path | None = None,
    camera: str = "cam_high",
    tactile_source: TactileSource = "concat_tb",
    episodes: list[int] | None = None,
    push_to_hub: bool = False,
    mode: Literal["video", "image"] = "image",
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
):
    if not raw_dir.exists():
        raise FileNotFoundError(f"raw_dir {raw_dir} does not exist")

    hdf5_files = get_hdf5_files(raw_dir)
    state_dim = get_vector_dim(hdf5_files, "/observations/qpos")
    action_dim = get_vector_dim(hdf5_files, "/action")
    if state_dim != 8 or action_dim != 8:
        raise ValueError(f"Expected UniVTAC state/action dims 8/8, got {state_dim}/{action_dim}")

    rgb_image_shape = get_image_shape(hdf5_files, camera)
    tactile_image_shape = get_tactile_image_shape(hdf5_files, tactile_source)
    dataset_root = Path(root) if root is not None else HF_LEROBOT_HOME

    print(f"Found {len(hdf5_files)} hdf5 files")
    print(f"Using camera: {camera}")
    print(f"Using tactile source: {tactile_source}")
    print(f"Using RGB image feature shape: {rgb_image_shape}")
    print(f"Using tactile image feature shape: {tactile_image_shape}")
    print(f"Using state/action dims: {state_dim}/{action_dim}")
    print(f"Writing dataset to: {dataset_root / repo_id}")

    dataset = create_empty_dataset(
        repo_id=repo_id,
        root=dataset_root,
        camera=camera,
        rgb_image_shape=rgb_image_shape,
        tactile_image_shape=tactile_image_shape,
        mode=mode,
        dataset_config=dataset_config,
    )
    try:
        dataset = populate_dataset(
            dataset=dataset,
            hdf5_files=hdf5_files,
            camera=camera,
            tactile_source=tactile_source,
            task=task,
            episodes=episodes,
        )
    finally:
        dataset.stop_image_writer()

    if push_to_hub:
        dataset.push_to_hub()


if __name__ == "__main__":
    tyro.cli(port_univtac_tac_pcae_rdp_resgate)

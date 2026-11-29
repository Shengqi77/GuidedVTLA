import dataclasses
from typing import ClassVar

import einops
import numpy as np

from openpi import transforms


def make_univtac_example_xsq() -> dict:
    """Creates a random input example for UniVTAC policy tests."""
    return {
        "state": np.ones((8,), dtype=np.float32),
        "images": {
            "cam_high": np.random.randint(256, size=(270, 480, 3), dtype=np.uint8),
        },
        "prompt": "Insert the HDMI plug into the port",
    }


def _parse_univtac_image(img) -> np.ndarray:
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.floating):
        img = (255 * img).astype(np.uint8)
    if img.ndim != 3:
        raise ValueError(f"Expected image with 3 dims, got {img.shape}")
    if img.shape[0] == 3:
        return einops.rearrange(img, "c h w -> h w c")
    return img


@dataclasses.dataclass(frozen=True)
class UniVTACInputsXSQ(transforms.DataTransformFn):
    """Inputs for UniVTAC vision-only data.

    Expected inputs:
    - images: dict containing cam_high, and optionally cam_wrist.
    - state: [8] = 7 Franka joints + gripper qpos.
    - actions: [action_horizon, 8] during training.
    """

    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("cam_high", "cam_wrist")

    def __call__(self, data: dict) -> dict:
        in_images = data["images"]
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")
        if "cam_high" not in in_images:
            raise ValueError("UniVTAC vision-only input requires images['cam_high']")

        base_image = _parse_univtac_image(in_images["cam_high"])
        wrist_image = _parse_univtac_image(in_images["cam_wrist"]) if "cam_wrist" in in_images else np.zeros_like(base_image)

        inputs = {
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_ if "cam_wrist" in in_images else np.False_,
                "right_wrist_0_rgb": np.False_,
            },
            "state": np.asarray(data["state"], dtype=np.float32),
        }

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class UniVTACOutputsXSQ(transforms.DataTransformFn):
    """Outputs for UniVTAC inference."""

    action_dim: int = 8

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim], dtype=np.float32)}

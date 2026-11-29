import dataclasses
from typing import ClassVar

import einops
import numpy as np

from openpi import transforms


def make_ur7e_example() -> dict:
    """Creates a random input example for the UR7E policy."""
    return {
        "state": np.ones((7,)),
        "images": {
            "cam_high": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "cam_left_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "cam_right_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
        },
        "prompt": "do something",
    }


def make_ur7e_tactile_example() -> dict:
    """Creates a random input example for the tactile UR7E policy."""
    example = make_ur7e_example()
    example["images"] = {
        **example["images"],
        "cam_tactile_current": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
        "cam_tactile_prev": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
        "cam_tactile_initial": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
    }
    return example


def _parse_ur7e_image(img) -> np.ndarray:
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.floating):
        img = (255 * img).astype(np.uint8)
    if img.shape[0] == 3:
        img = einops.rearrange(img, "c h w -> h w c")
    return img


def _parse_ur7e_image_or_sequence(img) -> np.ndarray:
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.floating):
        img = (255 * img).astype(np.uint8)
    if img.ndim == 3:
        return _parse_ur7e_image(img)
    if img.ndim != 4:
        raise ValueError(f"Expected image sequence with 4 dims, got {img.shape}")
    if img.shape[1] in (1, 3):
        return einops.rearrange(img, "t c h w -> t h w c")
    return img


@dataclasses.dataclass(frozen=True)
class UR7EInputs(transforms.DataTransformFn):
    """Inputs for UR7E data.

    Expected inputs:
    - images: dict[name, img] where img is [channel, height, width] or [height, width, channel].
    - state: [7] = 6 arm joints + gripper.
    - actions: [action_horizon, 7] during training.
    """

    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("cam_high", "cam_left_wrist", "cam_right_wrist")

    def __call__(self, data: dict) -> dict:
        in_images = data["images"]
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")

        base_image = _parse_ur7e_image(in_images["cam_high"])
        left_wrist_image = (
            _parse_ur7e_image(in_images["cam_left_wrist"])
            if "cam_left_wrist" in in_images
            else np.zeros_like(base_image)
        )
        right_wrist_image = (
            _parse_ur7e_image(in_images["cam_right_wrist"])
            if "cam_right_wrist" in in_images
            else np.zeros_like(base_image)
        )

        inputs = {
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": left_wrist_image,
                "right_wrist_0_rgb": right_wrist_image,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_ if "cam_left_wrist" in in_images else np.False_,
                "right_wrist_0_rgb": np.True_ if "cam_right_wrist" in in_images else np.False_,
            },
            "state": np.asarray(data["state"]),
        }

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class UR7ETactileCorrectionInputs(transforms.DataTransformFn):
    """Inputs for UR7E RDP-style tactile correction data.

    Regular RGB cameras go to the PI0 image slots. The single tactile camera is
    kept in ``extended_obs`` as a horizon sequence for the correction tokenizer
    decoder.
    """

    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    TACTILE_KEYS: ClassVar[tuple[str, ...]] = ("cam_tactile",)

    def __call__(self, data: dict) -> dict:
        in_images = data["images"]
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"Expected RGB images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")

        base_image = _parse_ur7e_image(in_images["cam_high"])
        left_wrist_image = (
            _parse_ur7e_image(in_images["cam_left_wrist"])
            if "cam_left_wrist" in in_images
            else np.zeros_like(base_image)
        )
        right_wrist_image = (
            _parse_ur7e_image(in_images["cam_right_wrist"])
            if "cam_right_wrist" in in_images
            else np.zeros_like(base_image)
        )

        raw_extended_obs = data.get("extended_obs", {})
        missing_tactile = [key for key in self.TACTILE_KEYS if key not in raw_extended_obs]
        if missing_tactile:
            raise ValueError(f"Missing tactile extended_obs keys: {missing_tactile}")

        inputs = {
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": left_wrist_image,
                "right_wrist_0_rgb": right_wrist_image,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_ if "cam_left_wrist" in in_images else np.False_,
                "right_wrist_0_rgb": np.True_ if "cam_right_wrist" in in_images else np.False_,
            },
            "extended_obs": {key: _parse_ur7e_image_or_sequence(raw_extended_obs[key]) for key in self.TACTILE_KEYS},
            "state": np.asarray(data["state"]),
        }

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class UR7ETactileInputs(transforms.DataTransformFn):
    """Inputs for UR7E tactile-MoE data.

    Expected inputs:
    - images: UR7E RGB cameras plus cam_tactile_current/prev/initial.
    - state: [7] = 6 arm joints + gripper.
    - actions: [action_horizon, 7] during training.
    """

    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = (
        "cam_high",
        "cam_left_wrist",
        "cam_right_wrist",
        "cam_tactile_current",
        "cam_tactile_prev",
        "cam_tactile_initial",
    )

    def __call__(self, data: dict) -> dict:
        in_images = data["images"]
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")

        base_image = _parse_ur7e_image(in_images["cam_high"])
        left_wrist_image = (
            _parse_ur7e_image(in_images["cam_left_wrist"])
            if "cam_left_wrist" in in_images
            else np.zeros_like(base_image)
        )
        right_wrist_image = (
            _parse_ur7e_image(in_images["cam_right_wrist"])
            if "cam_right_wrist" in in_images
            else np.zeros_like(base_image)
        )

        tactile_image_names = {
            "tactile_current": "cam_tactile_current",
            "tactile_prev": "cam_tactile_prev",
            "tactile_initial": "cam_tactile_initial",
        }
        missing_tactile = [source for source in tactile_image_names.values() if source not in in_images]
        if missing_tactile:
            raise ValueError(f"Missing tactile images required for tactile route: {missing_tactile}")

        images = {
            "base_0_rgb": base_image,
            "left_wrist_0_rgb": left_wrist_image,
            "right_wrist_0_rgb": right_wrist_image,
        }
        for dest, source in tactile_image_names.items():
            images[dest] = _parse_ur7e_image(in_images[source])

        inputs = {
            "image": images,
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_ if "cam_left_wrist" in in_images else np.False_,
                "right_wrist_0_rgb": np.True_ if "cam_right_wrist" in in_images else np.False_,
            },
            "state": np.asarray(data["state"]),
        }

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class UR7EOutputs(transforms.DataTransformFn):
    """Outputs for UR7E inference."""

    action_dim: int = 7

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}

"""Checkpoint loading for the tac_pcae fused route."""

from __future__ import annotations

import dataclasses
import logging
import re

import flax.traverse_util
import numpy as np

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.download as download

logger = logging.getLogger(__name__)


_NEW_PARAM_PATTERN = re.compile(
    r".*(tactile_encoder|diff_in|diff_out|film_in|film_out|layer_proj|gate_head|gamma_head|beta_head|"
    r"tactile_route_in|tactile_route_out).*"
)


@dataclasses.dataclass(frozen=True)
class TacPCAECheckpointWeightLoader:
    """Loads a pi0.5 checkpoint into TacDiff perception + tactile-MoE action expert."""

    params_path: str

    def load(self, params: at.Params) -> at.Params:
        loaded_params = _model.restore_params(download.maybe_download(self.params_path), restore_type=np.ndarray)
        flat_ref = flax.traverse_util.flatten_dict(params)
        flat_loaded = flax.traverse_util.flatten_dict(loaded_params)

        result = dict(flat_ref)
        direct_count = 0
        mapped_count = 0
        initialized_new_count = 0
        skipped_count = 0

        for key, ref_value in flat_ref.items():
            loaded_value = flat_loaded.get(key)
            if loaded_value is not None and _same_shape(loaded_value, ref_value):
                result[key] = _cast_like(loaded_value, ref_value)
                direct_count += 1
                continue

            source_key = _base_mlp_key_for_tac_pcae_key(key)
            if source_key is not None:
                source_value = flat_loaded.get(source_key)
                if source_value is not None and _same_shape(source_value, ref_value):
                    result[key] = _cast_like(source_value, ref_value)
                    mapped_count += 1
                    continue

            if key not in flat_loaded and _NEW_PARAM_PATTERN.fullmatch(_key_path(key)):
                initialized_new_count += 1
            else:
                skipped_count += 1

        logger.info(
            "Loaded tac_pcae params: direct=%d moe_mapped=%d initialized_new=%d skipped=%d",
            direct_count,
            mapped_count,
            initialized_new_count,
            skipped_count,
        )
        return flax.traverse_util.unflatten_dict(result)


def _base_mlp_key_for_tac_pcae_key(key: tuple[object, ...]) -> tuple[object, ...] | None:
    parts = tuple(str(part) for part in key)
    prefix = ("PaliGemma", "llm", "layers", "moe_1")
    if len(parts) < len(prefix) + 2 or parts[: len(prefix)] != prefix:
        return None

    expert_name = parts[len(prefix)]
    param_name = parts[len(prefix) + 1 :]
    if expert_name != "shared" and not expert_name.startswith("expert_"):
        return None
    if param_name not in {("gating_einsum",), ("linear",)}:
        return None
    return (*prefix[:-1], "mlp_1", *param_name)


def _key_path(key: tuple[object, ...]) -> str:
    return "/".join(str(part) for part in key)


def _same_shape(value, ref_value) -> bool:
    return getattr(value, "shape", None) == getattr(ref_value, "shape", None)


def _cast_like(value, ref_value):
    ref_dtype = getattr(ref_value, "dtype", None)
    if ref_dtype is not None and getattr(value, "dtype", None) != ref_dtype:
        return value.astype(ref_dtype)
    return value

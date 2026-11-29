# Data preparation

The published task archives include the LeRobot datasets and prepared tactile features. After extraction, set `HF_LEROBOT_HOME` to `lerobot/` and `GUIDED_DATA_ROOT` to `tactile/`; no conversion is needed before training.

The training entry point expects one LeRobot dataset named `univtac_<task>_sim` under `HF_LEROBOT_HOME`. State and action contain seven joint coordinates plus the gripper coordinate (8 dimensions). Preserve the source action convention and image keys used by the included transforms.

```text
<lerobot-root>/univtac_<task>_sim/
  meta/episodes.jsonl
  data/                         LeRobot parquet data
  videos/                       Image/video data according to the conversion mode
  marker_scalar_seq/
    _stats.json                 aggregate.K_TRANS and aggregate.K_CUM
    episode_000000.npy          [T, 2], transient and cumulative values
  marker_field_seq/             Compatibility sidecar checked by the original factory
  proprio_hist/                 Compatibility sidecar checked by the original factory
  simtac_seq/
    tac_left/episode_000000.npy  uint8 [T, 128, 128, 3]
    tac_right/episode_000000.npy
```

`scripts/prepare_data.py <task> [<task> ...]` derives signed scalars from the original **unclipped cumulative** channel. It verifies episode lengths, finite values, unchanged cumulative values, positive/negative transient values, and matching tactile files. Output goes to `GUIDED_DATA_ROOT/<task>/marker_scalar_seq`, separate from the input dataset. Source hashes and per-episode checks are recorded in a manifest.

Do not apply this conversion to a cumulative cache that was clipped or otherwise changed: information lost before differencing cannot be recovered. Dataset splits and episode membership are supplied by the prepared source dataset; this script does not select a train/test split.

## Raw simulation data utilities

The original conversion utilities are included under `data_processing/`:

1. `convert_dataset.py` converts UniVTAC HDF5 observations/actions to LeRobot. Inspect `--help` and explicitly pass `--no-push-to-hub` for local conversion.
2. `generate_motion_scalars.py` and `generate_motion_fields.py` generate motion sidecars.
3. `generate_tactile_images.py` exports tactile RGB windows from HDF5.
4. `generate_state_history.py` generates history sidecars with matching normalization.
5. `prepare_sidecars.py` orchestrates the sidecar tools for an already converted dataset. It recalibrates and writes constants in its conversion module, so use a separate working copy per concurrently converted task.

These utilities reflect the original HDF5 schema. New datasets require schema inspection, task-specific calibration, and newly computed state/action normalization. The bundled calibration and normalization are for the original setup only.

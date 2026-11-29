# Data preparation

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

`scripts/prepare_signed.py <task> [<task> ...]` derives signed scalars from the original **unclipped cumulative** channel. It verifies episode lengths, finite values, unchanged cumulative values, positive/negative transient values, and matching tactile files. Output goes to `GUIDED_SIGNED_DATA_ROOT/<task>/marker_scalar_seq`, separate from the input dataset. Source hashes and per-episode checks are recorded in a manifest.

Do not apply this conversion to a cumulative cache that was clipped or otherwise changed: information lost before differencing cannot be recovered. Dataset splits and episode membership are supplied by the prepared source dataset; this script does not select a train/test split.

## Raw simulation data utilities

The original conversion utilities are included under `XSQ_data_convert/`:

1. `convert_univtac_act_hdf5_to_lerobot_tac_pcae_rdp_resgate_xsq.py` converts UniVTAC HDF5 observations/actions to LeRobot. Inspect `--help` and explicitly pass `--no-push-to-hub` for local conversion.
2. `gen_marker_scalar_seq_08_1_sim_xsq.py` and `gen_marker_field_seq_10_1_sim_xsq.py` generate motion sidecars.
3. `gen_simtac_seq_from_hdf5_xsq.py` exports tactile RGB windows from HDF5.
4. `gen_proprio_hist_sim_xsq.py` generates history sidecars with matching normalization.
5. `convert_sim_task_11_final_1_xsq.py` orchestrates the sidecar tools for an already converted dataset. It recalibrates and writes constants in its conversion module, so use a separate working copy per concurrently converted task.

These utilities reflect the original HDF5 schema. New datasets require schema inspection, task-specific calibration, and newly computed state/action normalization. The bundled calibration and normalization are for the original setup only.

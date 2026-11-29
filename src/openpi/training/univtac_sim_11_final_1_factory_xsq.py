"""GuidedVTLA simulation configuration and data transforms."""
from __future__ import annotations

import dataclasses
import os

import openpi.training.config as _config
import openpi.training.univtac_insert_tube_08_1_sim_config_xsq as cfg08
import openpi.training.univtac_insert_tube_10_1_sim_config_xsq as cfg10
import openpi.training.univtac_insert_tube_11_final_1_simrgb_config_xsq as rgb
from openpi.models.pi0_tac_11_final_1_simrgb_xsq import Pi0Tac11Final1SimRGBConfig

LEROBOT_ROOT = os.environ.get("HF_LEROBOT_HOME", cfg10.HF_LEROBOT_HOME)


TASKS = {
    "insert_hole": "Insert the peg into the hole",
    "lift_bottle": "Lift the bottle",
    "put_bottle_in_shelf": "Put the bottle in the shelf",
    "lift_can": "Lift the can",
    # Anchor-free tasks: no untouched frames anywhere, so no bias can be calibrated and the
    # cur - cur[0] reference is used instead. Admitted only after conversion passed the same
    # checks as the bias-based tasks: K calibration 1.000/0.830, 50/50 episodes varying.
    "insert_HDMI": "Insert the HDMI connector",
    "grasp_classify": "Grasp the object",
    "pull_out_key": "Pull out the key",
}

SIDECARS = ("marker_scalar_seq", "marker_field_seq", "simtac_seq", "proprio_hist")


def _repo_dir(task: str) -> str:
    return os.path.join(LEROBOT_ROOT, "univtac_%s_sim" % task)


def _check_sidecars(task: str) -> None:

    # Serving reads no training data: observations come from the client and the norm stats
    # from the checkpoint. Only the serve script sets this; training never does, so the guard
    # that catches a silently-zeroed fast expert during training stays in force.
    import os as _os
    if _os.environ.get("OPENPI_SERVE_WITHOUT_DATA") == "1":
        return
    """Fail here, not 20 GPU-hours later. Each of these has a silent-fallback path in the model."""
    repo = _repo_dir(task)
    missing = [s for s in SIDECARS if not os.path.isdir(os.path.join(repo, s))]
    if missing:
        raise FileNotFoundError(
            "univtac_%s_sim is missing %s under %s. The model falls back to zeros for each of "
            "these, and its zero-init residual head turns that into an exact no-op -- training "
            "would converge and log normally with the fast expert doing nothing. Run "
            "XSQ_data_convert/convert_sim_task_11_final_1_xsq.py first."
            % (task, missing, repo))


def make_config(task: str, num_train_steps: int = 20_000,
                batch_size: int = 64) -> _config.TrainConfig:
    if task not in TASKS:
        raise KeyError("unknown or not-ready task %r; ready: %s" % (task, sorted(TASKS)))
    _check_sidecars(task)

    repo_id = "univtac_%s_sim" % task
    name = "univtac_%s_11_final_1_simrgb" % task


    base = rgb.make_config(num_train_steps=num_train_steps, batch_size=batch_size)

    model = dataclasses.replace(base.model)
    assert isinstance(model, Pi0Tac11Final1SimRGBConfig)

    data = dataclasses.replace(
        base.data,
        repo_id=repo_id,
        default_prompt=TASKS[task],
        marker_seq_dir=os.path.join(_repo_dir(task), "marker_scalar_seq"),
        tac_dir=os.path.join(_repo_dir(task), "simtac_seq"),
        assets=_config.AssetsConfig(
            assets_dir=os.path.join(cfg10.OPENPI_ROOT, "assets", repo_id),
            asset_id=repo_id,
        ),
    )
    return dataclasses.replace(base, name=name, exp_name=name, model=model, data=data)


def get_configs() -> list[_config.TrainConfig]:
    return [make_config(t) for t in sorted(TASKS)]

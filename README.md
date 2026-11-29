<div align="center">

# GuidedVTLA

**Proactive Tactile Guidance and Reactive Tactile Refinement**

[Project Page](https://shengqi77.github.io/GuidedVTLA/) · [Code](https://github.com/Shengqi77/GuidedVTLA)

</div>

## Installation

Linux, Python 3.11, and CUDA are required. Install UniVTAC in a separate environment for simulation.

```bash
git clone https://github.com/Shengqi77/GuidedVTLA.git
cd GuidedVTLA
uv venv --python 3.11
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
source .venv/bin/activate
```

## Data Preparation

Prepare the datasets following [Data Preparation](docs/DATA.md), then generate signed tactile features:

```bash
export HF_LEROBOT_HOME=/path/to/lerobot
export GUIDED_SIGNED_DATA_ROOT="$PWD/data"
python scripts/prepare_signed.py lift_can
```

## Training

The default configuration uses four GPUs, a batch size of 64, and 20,000 training steps.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train_signed.py \
  --task lift_can \
  --data-root "$HF_LEROBOT_HOME" \
  --signed-data-root "$GUIDED_SIGNED_DATA_ROOT" \
  --pretrained /path/to/pi05_base/params \
  --run-name signed_rgb
```

Checkpoints are saved to `checkpoints/guidedvtla_signed_<task>/<run-name>/`. Add `--resume` to continue training.

## Evaluation

Start the policy server:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/serve_signed.py \
  --task lift_can --checkpoint /path/to/checkpoint/19999 \
  --host 0.0.0.0 --port 9160
```

Install the UniVTAC adapter:

```bash
python scripts/install_univtac.py \
  --univtac-root /path/to/UniVTAC \
  --host POLICY_SERVER_HOST --port 9160
```

In the UniVTAC environment, install `packages/openpi-client` and run from the UniVTAC root:

```bash
python policy/guidedvtla_signed/eval_controls.py \
  lift_can \
  policy/guidedvtla_signed/task_config_lift_can.yml \
  policy/guidedvtla_signed/lift_can.yml \
  --start_seed 1000000 --max_seed 1000049 --total_num 50 --headless
```

Supported tasks: `lift_can`, `lift_bottle`, `pull_out_key`, `grasp_classify`, `insert_hole`, `insert_tube`, `insert_HDMI`, and `put_bottle_in_shelf`. Task settings are in `configs/tasks.json`.

## Acknowledgements

Built on [OpenPI](https://github.com/Physical-Intelligence/openpi). We thank the OpenPI and UniVTAC teams for their work.

## License

Code is distributed under [Apache-2.0](LICENSE). Model weights, datasets, and simulator assets are provided separately under their respective licenses.

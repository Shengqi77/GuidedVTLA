<h1 align="center">GuidedVTLA</h1>

<p align="center">
  <strong>Proactive Tactile Guidance · Reactive Tactile Refinement</strong><br>
  Contact-aware action generation and refinement for robotic manipulation
</p>

<p align="center">
  🌍 <strong>Project page:</strong> <a href="https://shengqi77.github.io/GuidedVTLA/">shengqi77.github.io/GuidedVTLA</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-4B7096?style=flat-square" alt="Python 3.11">
  <img src="https://img.shields.io/badge/JAX-0.5.3-64748B?style=flat-square" alt="JAX 0.5.3">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-748579?style=flat-square" alt="Apache 2.0 license"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> &nbsp; / &nbsp;
  <a href="#data-preparation">Data</a> &nbsp; / &nbsp;
  <a href="#training">Training</a> &nbsp; / &nbsp;
  <a href="#evaluation">Evaluation</a>
</p>

<p align="center">
  <img src="assets/figures/overview.png" alt="Comparison of VTLA architectures and contact-aware action refinement" width="100%">
  <br><sub>Shared tactile guidance coordinates action generation and online refinement.</sub>
</p>

<a id="installation"></a>

## 🚀 Installation

**Requirements:** Linux · Python 3.11 · CUDA. Use a separate environment for UniVTAC.

```bash
git clone https://github.com/Shengqi77/GuidedVTLA.git
cd GuidedVTLA
uv venv --python 3.11
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
source .venv/bin/activate
```

<a id="data-preparation"></a>

## 📝 Data Preparation

Prepare the [dataset and tactile sidecars](docs/DATA.md), then run:

```bash
export HF_LEROBOT_HOME=/path/to/lerobot
export GUIDED_DATA_ROOT="$PWD/data"
python scripts/prepare_data.py lift_can
```

<a id="training"></a>

## 🔥 Training

**Default setup:** 4 GPUs · batch size 64 · 20,000 steps.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py \
  --task lift_can \
  --data-root "$HF_LEROBOT_HOME" \
  --tactile-data-root "$GUIDED_DATA_ROOT" \
  --pretrained /path/to/pi05_base/params \
  --run-name default
```

Checkpoints are saved to `checkpoints/guidedvtla_<task>/<run-name>/`. Add `--resume` to continue training.

<a id="evaluation"></a>

## 🦾 Evaluation

**1. Start the policy server**

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/serve.py \
  --task lift_can --checkpoint /path/to/checkpoint/19999 \
  --host 0.0.0.0 --port 9160
```

<details>
<summary><strong>2. Set up UniVTAC and run evaluation</strong></summary>

Install the adapter:

```bash
python scripts/install_univtac.py \
  --univtac-root /path/to/UniVTAC \
  --host POLICY_SERVER_HOST --port 9160
```

In the UniVTAC environment:

```bash
pip install -e /path/to/GuidedVTLA/packages/openpi-client
cd /path/to/UniVTAC
python policy/guidedvtla/eval_controls.py \
  lift_can \
  policy/guidedvtla/task_config_lift_can.yml \
  policy/guidedvtla/lift_can.yml \
  --start_seed 1000000 --max_seed 1000049 --total_num 50 --headless
```

</details>

<details>
<summary><strong>Supported tasks</strong></summary>

| Manipulation | Insertion |
| :--- | :--- |
| `lift_can` | `insert_hole` |
| `lift_bottle` | `insert_tube` |
| `pull_out_key` | `insert_HDMI` |
| `grasp_classify` | |
| `put_bottle_in_shelf` | |

Task settings: [`configs/tasks.json`](configs/tasks.json).

</details>

<a id="acknowledgements"></a>

## ❤️ Acknowledgements

Built on [OpenPI](https://github.com/Physical-Intelligence/openpi). We thank the OpenPI and UniVTAC teams for their work.

Code: [Apache-2.0](LICENSE). Model weights, datasets, and simulator assets retain their respective licenses.

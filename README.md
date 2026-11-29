<h1 align="center">GuidedVTLA</h1>

<p align="center">Where Proactive Tactile Guidance Meets Reactive Tactile Refinement</p>

<p align="center">
  <a href="https://shengqi77.github.io/GuidedVTLA-Web/assets/GuidedVTLA.pdf?v=bd3432e2ba28"><strong>📝 Paper</strong></a>
  &nbsp; · &nbsp;
  <a href="https://shengqi77.github.io/GuidedVTLA-Web/"><strong>🌍 Project Page</strong></a>
  &nbsp; · &nbsp;
  <a href="https://huggingface.co/datasets/XSQ77/GuidedVTLA-UniVTAC"><strong>📦 Training Data</strong></a>
</p>

<p align="center">
  <a href="#quick-start">Step I · Install</a> &nbsp;|&nbsp;
  <a href="#data-preparation">Step II · Prepare Data</a> &nbsp;|&nbsp;
  <a href="#training">Step III · Train</a> &nbsp;|&nbsp;
  <a href="#evaluation">Step IV · Evaluate</a>
</p>

<p align="center">
  <img src="assets/figures/overview.png" alt="GuidedVTLA overview: proactive tactile guidance and contact-aware action refinement" width="900">
</p>

**GuidedVTLA** uses shared tactile guidance for action generation and online refinement in contact-rich manipulation.

<a id="quick-start"></a>
<a id="installation"></a>

## 🚀 Step I · Installation

Install on Linux with CUDA and [uv](https://docs.astral.sh/uv/getting-started/installation/). The commands below use Python 3.11 and the locked dependencies.

```bash
git clone https://github.com/Shengqi77/GuidedVTLA.git
cd GuidedVTLA
uv venv --python 3.11
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
source .venv/bin/activate
```

<a id="data-preparation"></a>

## 📝 Step II · Data Preparation

Download `archives/lift_can.tar.gz` from [🤗 Hugging Face](https://huggingface.co/datasets/XSQ77/GuidedVTLA-UniVTAC/tree/main/archives) or [ModelScope](https://www.modelscope.cn/datasets/SHENGQIXU/GuidedVTLA-UniVTAC). The archive includes the prepared tactile features.

From the GuidedVTLA repository, run:

```bash
DATA_ROOT="$PWD/datasets"
mkdir -p "$DATA_ROOT"
tar -xzf /path/to/lift_can.tar.gz -C "$DATA_ROOT"
export HF_LEROBOT_HOME="$DATA_ROOT/lerobot"
export GUIDED_DATA_ROOT="$DATA_ROOT/tactile"
```

Extract additional task archives into the same directory. See the [data guide](docs/DATA.md) for the dataset layout.

<a id="training"></a>

## 🔥 Step III · Training

The example trains Lift Can with **4 GPUs**, a **batch size of 64**, and **20,000 steps**. Set `--pretrained` to your `pi05_base` parameters directory.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py \
  --task lift_can \
  --data-root "$HF_LEROBOT_HOME" \
  --tactile-data-root "$GUIDED_DATA_ROOT" \
  --pretrained /path/to/pi05_base/params \
  --run-name default
```

Checkpoints are saved under `checkpoints/guidedvtla_<task>/<run-name>/`. Add `--resume` to continue an existing run.

<a id="evaluation"></a>

## 🦾 Step IV · UniVTAC Evaluation

Start the policy server with the final checkpoint from the training example:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/serve.py \
  --task lift_can \
  --checkpoint checkpoints/guidedvtla_lift_can/default/19999 \
  --host 0.0.0.0 --port 9160
```

Follow the **[evaluation guide](docs/EVALUATION.md)** to install the adapter and run the simulator. It also lists all eight task names.

## ❤️ Acknowledgements

Built on [OpenPI](https://github.com/Physical-Intelligence/openpi). We thank the OpenPI and UniVTAC teams for their work.

---

Code is released under [Apache-2.0](LICENSE). Model weights, datasets, and simulator assets retain their respective licenses.

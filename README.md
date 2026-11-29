<h1 align="center">
  <img src="assets/figures/title.svg?v=pastel" width="900" alt="GuidedVTLA: Where Proactive Tactile Guidance Meets Reactive Tactile Refinement">
</h1>

<p align="center">
  <a href="https://shengqi77.github.io/GuidedVTLA-Web/"><img src="https://img.shields.io/badge/Project-Website-6E83C6?style=for-the-badge&amp;labelColor=555555" alt="Project Website"></a>
  <a href="https://shengqi77.github.io/GuidedVTLA-Web/assets/GuidedVTLA.pdf?v=bd3432e2ba28"><img src="https://img.shields.io/badge/Paper-PDF-6E83C6?style=for-the-badge&amp;labelColor=555555" alt="Paper PDF"></a>
  <a href="#data-preparation"><img src="https://img.shields.io/badge/Training-Data-6E83C6?style=for-the-badge&amp;labelColor=555555" alt="Training Data"></a>
  <a href="#checkpoints"><img src="https://img.shields.io/badge/Model-Checkpoints-6E83C6?style=for-the-badge&amp;labelColor=555555" alt="Checkpoints"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#data-preparation">Data Preparation</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#evaluation">Evaluation</a>
</p>

## Conceptual Overview

<p align="center">
  <img src="assets/figures/overview.png" alt="GuidedVTLA overview: proactive tactile guidance and contact-aware action refinement" width="900">
</p>

**GuidedVTLA** uses shared tactile guidance for action generation and online refinement in contact-rich manipulation.

## Method Framework

<p align="center">
  <a href="assets/figures/method.webp"><img src="assets/figures/method.webp" alt="GuidedVTLA architecture showing shared tactile guidance for slow expert routing and fast spectral refinement" width="900"></a>
</p>

Both experts use the same tactile guidance: the slow expert uses it to route action generation, while the fast expert uses it to control the strength of low-frequency corrections during execution.

<a id="quick-start"></a>
<a id="installation"></a>

## 🛠️ Installation

Install on Linux with CUDA and [uv](https://docs.astral.sh/uv/getting-started/installation/). The commands below use Python 3.11 and the locked dependencies.

```bash
git clone https://github.com/Shengqi77/GuidedVTLA.git
cd GuidedVTLA
uv venv --python 3.11
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
source .venv/bin/activate
```

<a id="data-preparation"></a>

## 📝 Data Preparation

Download `archives/lift_can.tar.gz` from [🤗 Hugging Face](https://huggingface.co/datasets/XSQ77/GuidedVTLA-UniVTAC/tree/main/archives) or <a href="https://www.modelscope.cn/datasets/SHENGQIXU/GuidedVTLA-UniVTAC"><img src="assets/figures/modelscope.svg" alt="" width="16" height="16"> ModelScope</a>. The archive includes the prepared tactile features.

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

## 🔥 Training

### Step I · Set the training inputs

Set the two paths from [Data Preparation](#data-preparation) and locate your `pi05_base` parameters directory.

### Step II · Run training

The Lift Can example uses **4 GPUs**, a **batch size of 64**, and **20,000 steps**.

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
<a id="checkpoints"></a>

## 🦾 UniVTAC Evaluation

### Step I · Download the task checkpoint

Choose [🤗 Hugging Face](https://huggingface.co/XSQ77/GuidedVTLA-UniVTAC-CKPT) or <a href="https://www.modelscope.cn/models/SHENGQIXU/GuidedVTLA-UNIVTAC-CKPT"><img src="assets/figures/modelscope.svg" alt="" width="16" height="16"> ModelScope</a>. For Lift Can, download the whole `lift_can/19999/` folder, including `params/` and `assets/`. With the Hugging Face CLI:

```bash
hf download XSQ77/GuidedVTLA-UniVTAC-CKPT --include "lift_can/19999/**" --local-dir checkpoints
```

### Step II · Start the policy server

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/serve.py \
  --task lift_can \
  --checkpoint checkpoints/lift_can/19999 \
  --host 0.0.0.0 --port 9160
```

### Step III · Install the UniVTAC adapter

```bash
python scripts/install_univtac.py \
  --univtac-root /path/to/UniVTAC \
  --host POLICY_SERVER_HOST --port 9160
```

### Step IV · Run the simulator

Use the UniVTAC environment to run the Lift Can command in the [evaluation guide](docs/EVALUATION.md), which also lists all eight task names.

## ❤️ Acknowledgements

Built on [OpenPI](https://github.com/Physical-Intelligence/openpi). We thank the OpenPI and UniVTAC teams for their work.

---

Code is released under [Apache-2.0](LICENSE). Model weights, datasets, and simulator assets retain their respective licenses.

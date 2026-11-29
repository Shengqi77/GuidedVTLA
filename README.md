<h1 align="center">GuidedVTLA</h1>

<h3 align="center">
  Where Proactive Tactile Guidance<br>
  Meets Reactive Tactile Refinement
</h3>

<p align="center">
  <a href="https://shengqi77.github.io/GuidedVTLA-Web/assets/GuidedVTLA.pdf?v=bd3432e2ba28"><strong>📝 Paper</strong></a>
  &nbsp; · &nbsp;
  <a href="https://shengqi77.github.io/GuidedVTLA/"><strong>🌍 Project page</strong></a>
  &nbsp; · &nbsp;
  <a href="docs/DATA.md"><strong>📚 Documentation</strong></a>
  &nbsp; · &nbsp;
  <a href="https://huggingface.co/datasets/XSQ77/GuidedVTLA-UniVTAC"><strong>📦 Training Data</strong></a>
</p>

<p align="center">
  <img src="assets/figures/overview.png" alt="GuidedVTLA overview: proactive tactile guidance and contact-aware action refinement" width="100%">
</p>

**GuidedVTLA** is a slow–fast vision-tactile-language-action model for contact-rich manipulation. Shared tactile guidance coordinates action generation and online refinement, while a compact spectral subspace supports smooth corrections.

<p align="center">
  <a href="#installation">Installation</a> &nbsp; | &nbsp;
  <a href="#data-preparation">Data Preparation</a> &nbsp; | &nbsp;
  <a href="#training">Training</a> &nbsp; | &nbsp;
  <a href="#evaluation">Evaluation</a>
</p>

<a id="installation"></a>

## 🚀 Installation

**Linux · Python 3.11 · CUDA** &nbsp; — &nbsp; Dependencies are pinned in `uv.lock`.

```bash
git clone https://github.com/Shengqi77/GuidedVTLA.git
cd GuidedVTLA
uv venv --python 3.11
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
source .venv/bin/activate
```

<a id="data-preparation"></a>

## 📝 Data Preparation

Download the training data from [🤗 Hugging Face](https://huggingface.co/datasets/XSQ77/GuidedVTLA-UniVTAC) or [ModelScope](https://www.modelscope.cn/datasets/SHENGQIXU/GuidedVTLA-UniVTAC). Extract the task archives into one directory; tactile features are included. See the [data guide](docs/DATA.md) for the format.

Set the extracted data paths:

```bash
export HF_LEROBOT_HOME=/path/to/lerobot
export GUIDED_DATA_ROOT=/path/to/tactile
```

<a id="training"></a>

## 🔥 Training

The default recipe uses **4 GPUs**, a **batch size of 64**, and **20,000 steps**. Initialize training from the `pi05_base` weights; these are not included in the dataset.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py \
  --task lift_can \
  --data-root "$HF_LEROBOT_HOME" \
  --tactile-data-root "$GUIDED_DATA_ROOT" \
  --pretrained /path/to/pi05_base/params \
  --run-name default
```

Checkpoints: `checkpoints/guidedvtla_<task>/<run-name>/`. Add `--resume` to continue an existing run.

<a id="evaluation"></a>

## 🦾 Evaluation

Start the policy server with a trained checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/serve.py \
  --task lift_can \
  --checkpoint /path/to/checkpoint/19999 \
  --host 0.0.0.0 --port 9160
```

Run the simulator in a separate UniVTAC environment. See the **[evaluation guide](docs/EVALUATION.md)** for adapter setup, evaluation commands, and the eight supported tasks.

## ❤️ Acknowledgements

Built on [OpenPI](https://github.com/Physical-Intelligence/openpi). We thank the OpenPI and UniVTAC teams for their work.

---

Code is released under [Apache-2.0](LICENSE). Model weights, datasets, and simulator assets retain their respective licenses.

<h1 align="center">
  <img src="assets/figures/title.svg?v=pastel" width="900" alt="GuidedVTLA: Where Proactive Tactile Guidance Meets Reactive Tactile Refinement">
</h1>

<h3 align="center">ICLR 2027</h3>

<h3 align="center">
  <a href="https://shengqi77.github.io/GuidedVTLA-Web/assets/GuidedVTLA.pdf?v=bd3432e2ba28">&#128221; Paper</a>
  &nbsp; · &nbsp;
  <a href="https://shengqi77.github.io/GuidedVTLA-Web/">&#127757; Project Page</a>
  &nbsp; · &nbsp;
  <a href="https://huggingface.co/datasets/XSQ77/GuidedVTLA-UniVTAC">&#128230; Training Data</a>
  &nbsp; · &nbsp;
  <a href="https://huggingface.co/XSQ77/GuidedVTLA-UniVTAC-CKPT">&#128190; UniVTAC Models</a>
</h3>

<h3 align="center">
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#data-preparation">Data Preparation</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#evaluation">Evaluation</a>
</h3>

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

<p align="center"><em>Please kindly give us a star ⭐ if this project helps you.</em></p>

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

Each task archive includes demonstrations and prepared tactile features.

| Task | 🤗 Hugging Face | <img src="assets/figures/modelscope.svg" alt="" width="16" height="16"> ModelScope |
| :--- | :---: | :---: |
| Lift Can | [Download](https://huggingface.co/datasets/XSQ77/GuidedVTLA-UniVTAC/resolve/main/archives/lift_can.tar.gz?download=true) | [Download](https://www.modelscope.cn/datasets/SHENGQIXU/GuidedVTLA-UniVTAC/resolve/master/archives/lift_can.tar.gz) |
| Lift Bottle | [Download](https://huggingface.co/datasets/XSQ77/GuidedVTLA-UniVTAC/resolve/main/archives/lift_bottle.tar.gz?download=true) | [Download](https://www.modelscope.cn/datasets/SHENGQIXU/GuidedVTLA-UniVTAC/resolve/master/archives/lift_bottle.tar.gz) |
| Pull-out Key | [Download](https://huggingface.co/datasets/XSQ77/GuidedVTLA-UniVTAC/resolve/main/archives/pull_out_key.tar.gz?download=true) | [Download](https://www.modelscope.cn/datasets/SHENGQIXU/GuidedVTLA-UniVTAC/resolve/master/archives/pull_out_key.tar.gz) |
| Grasp Classify | [Download](https://huggingface.co/datasets/XSQ77/GuidedVTLA-UniVTAC/resolve/main/archives/grasp_classify.tar.gz?download=true) | [Download](https://www.modelscope.cn/datasets/SHENGQIXU/GuidedVTLA-UniVTAC/resolve/master/archives/grasp_classify.tar.gz) |
| Insert Hole | [Download](https://huggingface.co/datasets/XSQ77/GuidedVTLA-UniVTAC/resolve/main/archives/insert_hole.tar.gz?download=true) | [Download](https://www.modelscope.cn/datasets/SHENGQIXU/GuidedVTLA-UniVTAC/resolve/master/archives/insert_hole.tar.gz) |
| Insert Tube | [Download](https://huggingface.co/datasets/XSQ77/GuidedVTLA-UniVTAC/resolve/main/archives/insert_tube.tar.gz?download=true) | [Download](https://www.modelscope.cn/datasets/SHENGQIXU/GuidedVTLA-UniVTAC/resolve/master/archives/insert_tube.tar.gz) |
| Insert HDMI | [Download](https://huggingface.co/datasets/XSQ77/GuidedVTLA-UniVTAC/resolve/main/archives/insert_hdmi.tar.gz?download=true) | [Download](https://www.modelscope.cn/datasets/SHENGQIXU/GuidedVTLA-UniVTAC/resolve/master/archives/insert_hdmi.tar.gz) |
| Put Bottle in Shelf | [Download](https://huggingface.co/datasets/XSQ77/GuidedVTLA-UniVTAC/resolve/main/archives/put_bottle_in_shelf.tar.gz?download=true) | [Download](https://www.modelscope.cn/datasets/SHENGQIXU/GuidedVTLA-UniVTAC/resolve/master/archives/put_bottle_in_shelf.tar.gz) |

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

Set up **Isaac Sim 4.5 + Isaac Lab 2.1.1** using our [UniVTAC setup and evaluation guide](docs/EVALUATION.md). The simulator uses a separate Python 3.10 environment.

### Step I · Download the task checkpoint

| Task | 🤗 Hugging Face | <img src="assets/figures/modelscope.svg" alt="" width="16" height="16"> ModelScope |
| :--- | :---: | :---: |
| Lift Can | [Checkpoint](https://huggingface.co/XSQ77/GuidedVTLA-UniVTAC-CKPT/tree/main/lift_can/19999) | [Checkpoint](https://www.modelscope.cn/models/SHENGQIXU/GuidedVTLA-UNIVTAC-CKPT/files?path=lift_can%2F19999) |
| Lift Bottle | [Checkpoint](https://huggingface.co/XSQ77/GuidedVTLA-UniVTAC-CKPT/tree/main/lift_bottle/19999) | [Checkpoint](https://www.modelscope.cn/models/SHENGQIXU/GuidedVTLA-UNIVTAC-CKPT/files?path=lift_bottle%2F19999) |
| Pull-out Key | [Checkpoint](https://huggingface.co/XSQ77/GuidedVTLA-UniVTAC-CKPT/tree/main/pull_out_key/19999) | [Checkpoint](https://www.modelscope.cn/models/SHENGQIXU/GuidedVTLA-UNIVTAC-CKPT/files?path=pull_out_key%2F19999) |
| Grasp Classify | [Checkpoint](https://huggingface.co/XSQ77/GuidedVTLA-UniVTAC-CKPT/tree/main/grasp_classify/19999) | [Checkpoint](https://www.modelscope.cn/models/SHENGQIXU/GuidedVTLA-UNIVTAC-CKPT/files?path=grasp_classify%2F19999) |
| Insert Hole | [Checkpoint](https://huggingface.co/XSQ77/GuidedVTLA-UniVTAC-CKPT/tree/main/insert_hole/19999) | [Checkpoint](https://www.modelscope.cn/models/SHENGQIXU/GuidedVTLA-UNIVTAC-CKPT/files?path=insert_hole%2F19999) |
| Insert Tube | [Checkpoint](https://huggingface.co/XSQ77/GuidedVTLA-UniVTAC-CKPT/tree/main/insert_tube/19999) | [Checkpoint](https://www.modelscope.cn/models/SHENGQIXU/GuidedVTLA-UNIVTAC-CKPT/files?path=insert_tube%2F19999) |
| Insert HDMI | [Checkpoint](https://huggingface.co/XSQ77/GuidedVTLA-UniVTAC-CKPT/tree/main/insert_HDMI/19999) | [Checkpoint](https://www.modelscope.cn/models/SHENGQIXU/GuidedVTLA-UNIVTAC-CKPT/files?path=insert_HDMI%2F19999) |
| Put Bottle in Shelf | [Checkpoint](https://huggingface.co/XSQ77/GuidedVTLA-UniVTAC-CKPT/tree/main/put_bottle_in_shelf/19999) | [Checkpoint](https://www.modelscope.cn/models/SHENGQIXU/GuidedVTLA-UNIVTAC-CKPT/files?path=put_bottle_in_shelf%2F19999) |

Download the complete task directory, including `params/` and `assets/`. For Lift Can with the Hugging Face CLI:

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

## 📚 Citation

```bibtex
@article{xu2026guidedvtla,
  title={GuidedVTLA: Where Proactive Tactile Guidance Meets Reactive Tactile Refinement},
  author={Xu, Shengqi and Zhong, Guojin and Fan, Yutao and Lu, Tianyi and Zhu, Yuhan and Ling, Yutao and Du, Zhiying and Lu, Shunlin and Ye, Ziyi and Wu, Zuxuan and others},
  journal={arXiv preprint arXiv:2612.05631},
  year={2026}
}
```

## ❤️ Acknowledgements

Built on [OpenPI](https://github.com/Physical-Intelligence/openpi). We thank the OpenPI and UniVTAC teams for their work.

## 📧 Contact

If you have any questions, please contact [xushengqi25@m.fudan.edu.cn](mailto:xushengqi25@m.fudan.edu.cn).

---

Code is released under [Apache-2.0](LICENSE). Model weights, datasets, and simulator assets retain their respective licenses.



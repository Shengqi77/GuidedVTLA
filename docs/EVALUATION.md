# UniVTAC Evaluation

## Step I · Set up UniVTAC

Use separate environments for the policy server and simulator. They communicate over WebSocket and can run on the same machine or separate machines.

| Component | Evaluation environment |
| :--- | :--- |
| Simulator Python | 3.10 |
| NVIDIA Isaac Sim | 4.5.0 |
| NVIDIA Isaac Lab | 2.1.1 |
| TacEx | Modified source bundled with UniVTAC |
| Policy server Python | 3.11; see [Installation](../README.md#installation) |

Follow the [official UniVTAC installation guide](https://github.com/univtac/UniVTAC/blob/main/docs/Installation.md) on Linux with an NVIDIA GPU. It covers Isaac Sim, Isaac Lab, TacEx/UIPC, cuRobo, and simulator dependencies. The upstream installer provides a starting point:

```bash
git clone https://github.com/univtac/UniVTAC.git
cd UniVTAC
bash scripts/install.sh
conda activate UniVTAC
```

For manual installation, use Isaac Sim 4.5 and Isaac Lab 2.1.1. Install TacEx from UniVTAC's `third_party/TacEx`, which contains the required sensor adaptations.

## Step II · Start the policy server

Download a complete task checkpoint (`params/` and `assets/`) from the [checkpoint links](../README.md#checkpoints). Activate the GuidedVTLA environment with `source .venv/bin/activate` from its repository directory.

Start the policy server in the model environment:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/serve.py \
  --task lift_can --checkpoint /path/to/checkpoint/19999 \
  --host 0.0.0.0 --port 9160
```

Keep the server running. Set `POLICY_SERVER_HOST` below to `127.0.0.1` on a shared machine, or to the server's reachable IP address on separate machines. Port `9160` must be accessible from the simulator.

## Step III · Install the adapter

Run from the GuidedVTLA repository and environment on the simulator machine:

```bash
python scripts/install_univtac.py \
  --univtac-root /path/to/UniVTAC \
  --host POLICY_SERVER_HOST --port 9160
```

This creates `policy/guidedvtla/` with task configurations and calibration files. Existing adapter directories are preserved; rename one before reinstalling. To change only the connection, edit `host` and `port` in `policy/guidedvtla/<task>.yml`.

## Step IV · Run evaluation

In a separate terminal, activate the UniVTAC environment:

```bash
conda activate UniVTAC
pip install -e /path/to/GuidedVTLA/packages/openpi-client
cd /path/to/UniVTAC
python policy/guidedvtla/eval_controls.py \
  lift_can \
  policy/guidedvtla/task_config_lift_can.yml \
  policy/guidedvtla/lift_can.yml \
  --start_seed 1000000 --max_seed 1000049 --total_num 50 --headless
```

For a one-episode setup check, use `--start_seed 1000000 --max_seed 1000000 --total_num 1`. The first policy request may take longer while the model compiles.

For another task, replace all three `lift_can` occurrences and start the server with the matching task and checkpoint. Keep the supplied task configurations for evaluation.

## Supported tasks

| Manipulation | Insertion |
| :--- | :--- |
| `lift_can` | `insert_hole` |
| `lift_bottle` | `insert_tube` |
| `pull_out_key` | `insert_HDMI` |
| `grasp_classify` | |
| `put_bottle_in_shelf` | |

Task settings: [`configs/tasks.json`](../configs/tasks.json).

| Task | Execute steps | Step limit |
| :--- | :---: | :---: |
| `lift_can` | 16 | 500 |
| `lift_bottle` | 40 | 500 |
| `pull_out_key` | 16 | 300 |
| `grasp_classify` | 16 | 300 |
| `insert_hole` | 16 | 500 |
| `insert_tube` | 16 | 300 |
| `insert_HDMI` | 16 | 600 |
| `put_bottle_in_shelf` | 16 | 600 |

`execute_steps` controls how many actions are executed before requesting the next prediction; `step_limit` sets the episode's execution limit. These settings are supplied in the adapter's task YAML files.

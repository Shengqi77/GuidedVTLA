# UniVTAC Evaluation

Start the policy server in the model environment:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/serve.py \
  --task lift_can --checkpoint /path/to/checkpoint/19999 \
  --host 0.0.0.0 --port 9160
```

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

## Supported tasks

| Manipulation | Insertion |
| :--- | :--- |
| `lift_can` | `insert_hole` |
| `lift_bottle` | `insert_tube` |
| `pull_out_key` | `insert_HDMI` |
| `grasp_classify` | |
| `put_bottle_in_shelf` | |

Task settings: [`configs/tasks.json`](../configs/tasks.json).

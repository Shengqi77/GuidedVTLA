"""Portable entry point for the released signed-RGB training recipe."""
import argparse
import dataclasses
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('OPENPI_ROOT', str(ROOT))
sys.path[:0] = [str(ROOT/'guidedvtla'), str(ROOT/'src')]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True)
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--signed-data-root', type=Path, default=ROOT/'data')
    p.add_argument('--pretrained', required=True, help='pi05_base params directory or gs:// URI')
    p.add_argument('--run-name', default='signed_rgb')
    p.add_argument('--checkpoint-root', type=Path, default=ROOT/'checkpoints')
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--print-config', action='store_true')
    a = p.parse_args()
    os.environ.pop('OPENPI_SERVE_WITHOUT_DATA', None)
    scalar_dir = a.signed_data_root.resolve()/a.task/'marker_scalar_seq'
    if not (scalar_dir/'manifest.json').is_file() or not any(scalar_dir.glob('episode_*.npy')):
        raise FileNotFoundError(f'Prepare signed features first: {scalar_dir}')
    os.environ['HF_LEROBOT_HOME'] = str(a.data_root.resolve())
    os.environ['GUIDED_SIGNED_DATA_ROOT'] = str(a.signed_data_root.resolve())
    os.environ['PI05_BASE_PARAMS'] = a.pretrained
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    # Preserve the actual experiment's PyAV decoder selection.
    for name in ('lerobot.common.datasets.video_utils', 'lerobot.common.datasets.lerobot_dataset'):
        mod = __import__(name, fromlist=['x'])
        if hasattr(mod, 'get_safe_default_codec'):
            mod.get_safe_default_codec = lambda: 'pyav'
    import signed_config
    cfg = signed_config.make_config(a.task, a.steps, a.batch_size)
    cfg = dataclasses.replace(cfg, exp_name=a.run_name,
        checkpoint_base_dir=str(a.checkpoint_root.resolve()), resume=a.resume, overwrite=False)
    print(cfg, flush=True)
    if a.print_config:
        return
    spec = importlib.util.spec_from_file_location('openpi_training_entry', ROOT/'scripts/train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(cfg)

if __name__ == '__main__':
    main()

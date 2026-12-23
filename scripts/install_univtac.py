"""Install an isolated client into an existing UniVTAC checkout."""
import argparse
import json
from pathlib import Path
import shutil
import yaml

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--univtac-root', required=True, type=Path)
    p.add_argument('--host', required=True, help='Policy server hostname/IP reachable from the simulator')
    p.add_argument('--port', type=int, default=9160)
    a = p.parse_args()
    dest = a.univtac_root.resolve()/'policy/guidedvtla'
    if dest.exists():
        raise FileExistsError(f'{dest}: preserve or rename the existing client before installing')
    if not (a.univtac_root/'envs/_base_task.py').is_file():
        raise FileNotFoundError('Expected a UniVTAC checkout with envs/_base_task.py')
    shutil.copytree(ROOT/'deployment/univtac', dest, ignore=shutil.ignore_patterns('__pycache__'))
    tasks = json.loads((ROOT/'configs/tasks.json').read_text())
    (dest/'calibration').mkdir()
    for task, meta in tasks.items():
        path = dest/f'{task}.yml'
        cfg = yaml.safe_load(path.read_text())
        cfg.update(host=a.host, port=a.port, execute_steps=meta['execute_steps'], fast_steps=meta['fast_steps'])
        if meta['bias_npz']:
            source = ROOT/meta['bias_npz']
            target = dest/'calibration'/source.name
            shutil.copy2(source, target)
            cfg['bias_npz'] = str(target)
        else:
            cfg['bias_npz'] = None
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f'Installed {dest}')

if __name__ == '__main__':
    main()

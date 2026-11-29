"""Start the GuidedVTLA policy server; no training data are loaded."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['OPENPI_ROOT'] = str(ROOT)
os.environ['OPENPI_SERVE_WITHOUT_DATA'] = '1'
sys.path[:0] = [str(ROOT/'guidedvtla'), str(ROOT/'src'), str(ROOT/'data_processing')]

if __name__ == '__main__':
    from serve_runtime import main
    main()

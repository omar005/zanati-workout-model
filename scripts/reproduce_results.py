"""Replay the paper's frozen statistics without network, models or dependencies."""
import runpy
from pathlib import Path

if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).resolve().parents[1]/'paper/source/reproduce_results.py'),run_name='__main__')

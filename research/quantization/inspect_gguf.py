"""Inspect a bounded GGUF metadata prefix; do not load or run a model."""
import argparse
import json
from pathlib import Path
from gguf_metadata import read_metadata

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    args=parser.parse_args()
    print(json.dumps(read_metadata(args.model),indent=2))

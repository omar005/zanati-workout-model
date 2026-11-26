"""Inspect the historical recipe, or explicitly run it with exact local assets."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HISTORICAL=Path(__file__).resolve().parent/'historical'

def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true',help='Explicitly enter GPU training; otherwise only describe the recipe.')
    parser.add_argument('--data-dir',type=Path)
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--adapter-dir',type=Path)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    cfg=json.loads((ROOT/'configs/grounded5_training.json').read_text(encoding='utf-8'))
    if not args.execute:
        print(json.dumps({'action':'describe_only_no_model_load','recipe':cfg},indent=2));return
    if not all([args.data_dir,args.model_dir,args.adapter_dir,args.output_dir]):
        parser.error('--execute requires --data-dir, --model-dir, --adapter-dir and --output-dir')
    if args.output_dir.exists():parser.error('Use a fresh output directory; an existing training run is never overwritten.')
    for folder,key in [(args.data_dir,'data_files'),(args.adapter_dir,'adapter_files')]:
        if not folder.is_dir():parser.error('Required local asset directory is missing.')
        for filename,expected in cfg[key].items():
            path=folder/filename
            if not path.is_file() or digest(path)!=expected:
                parser.error(f'Historical asset checksum mismatch or missing file: {filename}')
    model=args.model_dir/'model.safetensors'
    if not model.is_file() or digest(model)!=cfg['base_weights_sha256']:
        parser.error('The exact pinned local base model is required; no automatic download is performed.')
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    sys.path[:0]=[str(HISTORICAL),str(HISTORICAL/'source')]
    import grounding_trial_train_20261113 as historical
    # The retained trainer resolves its data relative to HERE. Change this binding
    # rather than editing the preserved historical source or staging private data.
    historical.HERE=args.data_dir.resolve()
    packet={'model_dir':str(args.model_dir.resolve()),'adapter_dir':str(args.adapter_dir.resolve()),
            'adapter_files':cfg['adapter_files'],'tokenizer_sha256':cfg['tokenizer_sha256'],
            'reference_manifest_sha256':cfg['reference_manifest_sha256']}
    historical.train(packet,args.output_dir.resolve())

if __name__=='__main__':main()

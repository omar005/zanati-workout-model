"""Check exact release bytes; Git metadata and ignored local artifacts are excluded."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def verify():
    manifest=json.loads((ROOT/'REPOSITORY_MANIFEST.json').read_text(encoding='utf-8'))
    for entry in manifest['files']:
        p=ROOT/entry['path']
        assert p.resolve().is_relative_to(ROOT.resolve()) and p.is_file(),entry['path']
        assert p.stat().st_size==entry['bytes'],entry['path']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha256'],entry['path']
    provenance=json.loads((ROOT/'docs/source_code_provenance.json').read_text(encoding='utf-8'))
    for entry in provenance['files']:
        assert hashlib.sha256((ROOT/entry['path']).read_bytes()).hexdigest()==entry['sha256'],entry['path']
    return {'status':'release_and_historical_source_hashes_verified','files':len(manifest['files'])}

if __name__=='__main__':
    print(json.dumps(verify(),indent=2))

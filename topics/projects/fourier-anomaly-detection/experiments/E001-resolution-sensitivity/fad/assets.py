"""Offline pin checks for E001. The industrial routing lock contains the original HF hashes."""
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import subprocess
import sys

from safetensors import safe_open

EXPERIMENT = Path(__file__).resolve().parents[1]
ROOT = EXPERIMENT.parents[4]
HOME = Path.home() / 'vtc-runs/fad-e001'
MODEL = Path.home() / 'vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct'
MODEL_SHA = 'cc594898137f460bfe9f0759e9844b3ce807cfb5'
REAL_SHA = '6713deac4c5fb286c2139b2d674258a25af5ddde'
ASSET_LOCK = ROOT / 'topics/projects/industrial-visual-routing/experiments/E003-industrial-quality/results/assets.lock.json'
LOCK_SHA = 'bff4c6217e488ce30c491f58a0f8d4233f4acc5d863db6be9bb84c0ca38d7589'
HF_SHA = 'a22a4378d97d06b7a1d9abad6e0086d30fdea199'
HF_FILES = {
    'qwen2_vl/image_processing_qwen2_vl.py': '2e9d7c203e0f9557266c5e438080439ba74a6f108a8d3cf5d57951598e4091e7',
    'qwen2_5_vl/modeling_qwen2_5_vl.py': '076a9b98955abe003ad90f9240372996bbc72d9f24e303346f23b77735106cd7',
    'qwen2_5_vl/processing_qwen2_5_vl.py': '84b279fe5590af16d510733fc2701f375c48d827046443d71e643af7c072e807',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, doc):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(doc, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def verify_assets():
    if sha(ASSET_LOCK) != LOCK_SHA:
        raise ValueError('Reference lock changed')
    model = json.loads(ASSET_LOCK.read_bytes())['models']['7B']
    if model['revision'] != MODEL_SHA:
        raise ValueError('Unexpected model revision')
    versions = {'torch': '2.4.1+cu121', 'transformers': '4.49.0', 'pillow': '10.4.0',
                'numpy': '1.24.4', 'scipy': '1.10.1', 'torchvision': '0.19.1+cu121'}
    for pkg, version in versions.items():
        if md.version(pkg) != version:
            raise ValueError(f'{pkg}: {md.version(pkg)} != {version}')
    for name, expected in HF_FILES.items():
        if sha(md.distribution('transformers').locate_file('transformers/models/' + name)) != expected:
            raise ValueError(f'Transformers source mismatch: {name}')
    files = {}
    for name, entry in model['files'].items():
        file = MODEL / name
        if file.stat().st_size != entry['bytes'] or sha(file) != entry['sha256']:
            raise ValueError(f'Checkpoint mismatch: {file}')
        files[name] = dict(bytes=entry['bytes'], sha256=entry['sha256'])
    index = json.loads((MODEL / 'model.safetensors.index.json').read_bytes())['weight_map']
    shards = set(index.values())
    if len(shards) != 5 or len(index) != 729 or shards != {p.name for p in MODEL.glob('*.safetensors')}:
        raise ValueError('Unexpected tensor index')
    for shard in shards:
        with safe_open(MODEL / shard, framework='pt', device='cpu') as f:
            if set(f.keys()) != {k for k, v in index.items() if v == shard}:
                raise ValueError(f'Index does not match {shard}')
    return dict(model=str(MODEL), model_revision=MODEL_SHA, tensors=len(index), files=files,
                upstream=HF_SHA, hf_files=HF_FILES, versions=versions, asset_lock=LOCK_SHA)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'pip.freeze').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    dump(out / 'assets.json', verify_assets())
    print(sha(out / 'assets.json'), out / 'assets.json')

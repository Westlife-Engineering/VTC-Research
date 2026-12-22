"""Lock the E005 cohort and E008 assets. Only the scorer opens defect masks."""
import csv
import hashlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROUTING = HERE.parents[2] / 'industrial-visual-routing/experiments'
E5 = ROUTING / 'E005-divprune-anomaly-routing'
E6 = ROUTING / 'E006-diversity-anomaly-suppression'
sys.path.insert(0, str(E5))
import protocol as p

HOME = Path.home()
ARCHIVE = HOME / 'VTC-Research-routing-E006/.tmp/e006'
LOCK = HERE.parent / 'E008-qwen25vl-3b-fourier-finetune/models.lock.json'
METHODS = ['Vanilla', 'Fourier', 'DivPrune', 'AP', 'DINO', 'P61']
DATASETS = ['VisA', 'MVTec']
INFER_KEYS = 'id source category image_path sha256 pixel_sha size prompt'.split()


def encode(x):
    return json.dumps(x, allow_nan=False, separators=(',', ':'))


def dump(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write('\n')


def records(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def check_ids(expected, actual):
    assert len(expected) == len(set(expected)) and actual == expected, 'ID/order mismatch'


def blob(path):
    raw = Path(path).read_bytes()
    return hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()


def assets(cfg):
    lock = json.loads(LOCK.read_bytes())
    for name, model in zip(('vanilla', 'fourier'), lock['models'].values(), strict=True):
        path = Path(cfg[name])
        assert path.resolve().name == model['revision'] == cfg['revisions'][name]
        for filename, size in model['file_sizes_bytes'].items():
            assert (path / filename).stat().st_size == size
        for filename, value in model['git_blob_sha1'].items():
            assert blob(path / filename) == value, filename
        for filename, value in model['lfs_sha256'].items():
            assert p.hashfile(path / filename) == value, filename
        print(name, model['revision'], 'all files verified', flush=True)
    src = lock['upstream']['fourier_compressor']
    assert src['commit'] == cfg['revisions']['compressor']
    for filename, value in src['git_blob_sha1'].items():
        assert subprocess.check_output(['git', '--git-dir', cfg['bare'], 'rev-parse',
                                       src['commit'] + ':' + filename], text=True).strip() == value
        if filename.startswith('fourier_compressor/') and filename.endswith('.py'):
            assert blob(Path(cfg['upstream']) / filename) == value, filename
    dino = json.loads((E6 / 'experts/assets.json').read_bytes())['weights']['dinov2']
    assert p.hashfile(ARCHIVE / 'expert/weights' / dino['file']) == dino['sha256'] == cfg['revisions']['dino']
    print('Fourier-Compressor & DINO verified')


def cohort(ds):
    os.environ['R'] = str(ARCHIVE)
    banks, cal = p.jobs(ds, 'cal')
    _, test = p.jobs(ds, 'test')
    return dict(bank=sum(banks.values(), []), cal=cal, test=test)


def roles(ds, groups):
    old = {(r['dataset'], r['role']): r for r in csv.DictReader((E5/'results/roles.csv').open())}
    out = {}
    for role, rows in groups.items():
        frozen = old[ds, role]
        keys = [[s[k] for k in ('id', 'group_id', 'sha256', 'annotation_sha256')] for s in rows]
        identity = p.sha(encode(keys).encode())
        assert identity == frozen['identity_sha256'] and len(rows) == int(frozen['images'])
        assert sum(bool(s.get('micro')) for s in rows) == int(frozen['micro'])
        assert sum(s['gold'] for s in rows) == int(frozen['positive'])
        out[role] = dict(n=len(rows), identity=identity, ids=p.sha(encode([s['id'] for s in rows]).encode()))
    return out


def resolve(root, devices):
    lock = json.loads(LOCK.read_bytes())
    v, f = lock['models'].values()
    cfg = dict(run_id=root.name, root=str(root), base='4abc7300ab36e9f0c161b59f9b2d28ed59b04982',
               devices=devices, host='gpu41', round=1, start='2026-12-22T14:03:06+08:00',
               hard_seconds=21600, check_seconds=10800, disk_gib=30,
               methods=METHODS, keep=256, ratio='2/3', seed=42, replicates=2000,
               prompt=p.PROMPT, transform='RGB direct PIL bicubic 672x672', precision='BF16',
               attention='sdpa', batch=1, scorer='FP32 log_softmax first answer Yes - No (Python floats)',
               answer_ids=[9454,2753], alarm='score > sorted(cal)[ceil(.95*n)-1] per product & arm',
               vanilla=os.path.expanduser(v['gpu39_path']), fourier=os.path.expanduser(f['gpu39_path']),
               upstream=str(HOME/'vtc-envs/e007-train/lib/python3.10/site-packages'),
               bare=str(next(HOME.glob('vtc-runs/fourier-llava/bootstrap*/sources/Fourier-Compressor.git'))),
               revisions=dict(vanilla=v['revision'], fourier=f['revision'],
                              compressor=lock['upstream']['fourier_compressor']['commit'],
                              dino=json.loads((E6/'experts/assets.json').read_bytes())['weights']['dinov2']['sha256']),
               model_lock=p.hashfile(LOCK), data_lock=p.LOCK_SHA, manifest_root=str(ARCHIVE/'inputs'),
               datasets={}, analysis=str(HOME/'VTC-Research-routing/.tmp/ivr/analysis/bin/python'))
    owners = {}
    for ds in DATASETS:
        groups = cohort(ds)
        for role, rows in groups.items():
            for s in rows:
                for key in ('id','group_id','sha256','pixel_sha'):
                    owner = (ds, role, s['category'])
                    assert owners.setdefault((key, s[key]), owner) == owner
                assert Path(s['image_path']).is_file()
        meta = json.loads(p.LOCK.read_bytes())['data'][ds]
        cfg['datasets'][ds] = dict(roles=roles(ds, groups), revision=meta['revision'],
                                   manifest=meta['sha256'], smoke=[s['id'] for s in groups['cal'][:2]])
    dump(HERE/'resolved.json', cfg)
    dump(root/'resolved.json', cfg)


@lru_cache(None)
def visa_labels(file):
    with file.open() as f:
        return {r['image']: r['label'] for r in csv.DictReader(f)}


def geometry(s):
    import numpy as np
    from scipy import ndimage
    from PIL import Image
    import audit_inputs
    audit_inputs.check_mask(s)
    out = dict.fromkeys('area bbox aspect centroid components largest_fraction gt_count gt_indices defect_type'.split())
    if not s['gold']:
        return out
    with Image.open(s['mask_path']) as im:
        mask = np.asarray(im.convert('RGB') if im.mode == 'P' else im)
        if mask.ndim == 3:
            mask = mask[:, :, :3].max(2)
        mask = mask > 0
    h,w = mask.shape
    y,x = np.where(mask)
    labs,n = ndimage.label(mask, structure=np.ones((3,3)))
    largest = np.bincount(labs.ravel())[1:].max()
    assert n == len(s['components']) and largest == max(z['xywh_area'][4] for z in s['components'])
    # Positive area intersection, including native pixels straddling a cell boundary.
    ids = np.unique(np.concatenate([24*a + b for a in (24*y//h, (24*(y+1)-1)//h)
                                    for b in (24*x//w, (24*(x+1)-1)//w)]))
    assert set(ids) == set(s['target'][0])
    box = [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]
    assert box == s['box']
    typ = s['subtype']
    if s['source'] == 'VisA':
        file = Path(s['image_path']).parents[3] / 'image_anno.csv'
        typ = visa_labels(file).get(s['id'].split('/',1)[1])
    return dict(area=len(x)/(w*h), bbox=box, aspect=(box[2]-box[0])/(box[3]-box[1]),
                centroid=[(x.mean()+.5)/w,(y.mean()+.5)/h], components=n, largest_fraction=int(largest)/(w*h),
                gt_count=len(ids), gt_indices=ids.tolist(), defect_type=typ or None)


if __name__ == '__main__':
    resolve(Path(sys.argv[1]), [int(x) for x in sys.argv[2:]])

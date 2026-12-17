"""E006 identity, atomic receipts and the immutable E005 query order."""

from __future__ import annotations

import csv
import functools
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

import protocol as p  # The E005 module is resolved via runtime.sh.
from protocol import hashfile, require, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
R = Path(os.environ['R']).resolve()
H5 = Path(os.environ['H5']).resolve()
SNAP = Path(os.environ['SNAP']).resolve()
PLAN = '1abc5c96142d351597480445ed64cf8f4562d4c9'
REV = 'cc594898137f460bfe9f0759e9844b3ce807cfb5'
ENGINE = 'e23032709d8bfe96d19b90c5337d96b9a5578123aabd62bbd9de16df1388856b'
DS = ('VisA', 'MVTec', 'KSDD2')
HISTORY = ('D', 'V', 'AN', 'ST', 'DY')
GUARD = dict(gpu_hours=160, max_gpus=8, disk_gib=100, hours_from_first=30,
             stop_utc='2026-12-17T20:33:58Z')
require(__debug__ and R == ROOT / '.tmp/e006' and R != H5, 'use the dedicated worktree and runtime.sh')
require(p.HERE == HERE.parent / 'E005-divprune-anomaly-routing', 'wrong E005 protocol import')


def csv_rows(path):
    with open(path, newline='', encoding='utf8') as fp:
        return list(csv.DictReader(fp))


STUDY = csv_rows(HERE / 'matrix.csv')
INDUSTRIAL = csv_rows(HERE / 'industrial.csv')
ALL = tuple(row['id'] for row in STUDY + INDUSTRIAL)
SELECTORS = ALL[5:59]
DIRECT = ALL[59:61]
EXTERNAL = ALL[61:]
ANCHORS = tuple(row['id'] for row in STUDY if row['role'] == 'anchor')
require(len(STUDY) == 59 and len(INDUSTRIAL) == 5 and len(set(ALL)) == 64
        and ALL[:5] == HISTORY and len(ANCHORS) == 11
        and DIRECT == ('PatchCore224', 'AnomalyDINO672')
        and EXTERNAL == ('DINO192', 'PC_MAP_1', 'PC_MAP_5')
        and sum(row['role'] == 'sensitivity' for row in STUDY) == 35
        and sum(row['role'] == 'control' for row in STUDY) == 13, 'wrong grid')


def load(path):
    return json.loads(Path(path).read_bytes())


def encode(data):
    return json.dumps(data, allow_nan=False, separators=(',', ':'), sort_keys=True).encode()


def digest(data):
    return sha(encode(data))


def publish(src, dest):
    """No overwrites. A successful link publishes one file in a single operation."""
    dest = Path(dest)
    require(R in dest.parent.resolve().parents or dest.parent.resolve() == R, 'outside E006')
    os.link(src, dest)
    Path(src).unlink()


def put(path, data, *, pretty=False):
    path = Path(path)
    require(R in path.resolve().parents, 'refusing a write outside the run tree')
    path.parent.mkdir(exist_ok=True, parents=True)
    partial = path.with_name(f'.{path.name}.{uuid.uuid4().hex}')
    raw = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode()
           if pretty else encode(data))
    with partial.open('xb') as f:
        f.write(raw + b'\n')
        f.flush()
        os.fsync(f.fileno())
    partial.chmod(0o400)
    publish(partial, path)
    return hashfile(path)


def allocate(tag, parents=(), **cfg):
    """One logical Run, any number of separately preserved attempts."""
    import fcntl
    ctl = R / 'control'
    with (ctl / 'registry.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        meta = dict(tag=tag, plan=PLAN, parents=list(parents), scope=cfg, budgets=GUARD)
        target = ctl / (tag + '-id')
        if target.exists():
            path = run_dir(tag)
            existing = load(path / 'config.json')
            require(encode({k: existing[k] for k in meta}) == encode(meta), f'config drift for {tag}')
            return path
        run = subprocess.check_output([os.environ['TP'], '-B', 'tools/register_run.py',
                                       '--new-id', '--host', 'gpu41'], cwd=ROOT, text=True).strip()
        path = R / 'runs' / run
        path.mkdir(parents=True)
        put(path / 'config.json', dict(meta, run=run, created=time.time()), pretty=True)
        with target.open('x') as fp:
            print(run, file=fp)
        return path


def run_dir(tag):
    run = (R / 'control' / (tag + '-id')).read_text().strip()
    return R / ('preflight' if tag == 'preflight' else 'runs') / run


def previous(tag):
    return H5 / (H5 / (tag + '-id')).read_text().strip()


@functools.lru_cache(maxsize=16)
def cohort(ds, phase):
    banks, query = p.jobs(ds, phase)
    return banks, query


def grouped(rows):
    groups = {}
    for s in rows:
        groups.setdefault(s['category'], []).append(s)
    return groups


def keyset(rows):
    return digest([[s[k] for k in ('source', 'split', 'id', 'category', 'group_id', 'sha256',
                                  'pixel_sha', 'revision')] for s in rows])


def plan_check():
    require(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                    text=True).strip() == PLAN, 'wrong HEAD')
    subprocess.run(['sha256sum', '-c', '--quiet', run_dir('preflight') / 'design.sha256'],
                   cwd=ROOT, check=True)
    require(hashfile(SNAP/'sha256.txt') == load(SNAP/'accepted.json')['sha256'], 'snapshot list')
    subprocess.run(['sha256sum', '-c', '--quiet', 'sha256.txt'], cwd=SNAP, check=True)
    require(hashfile(SNAP/'shared/engine.py') == ENGINE, 'SDPA patch drift')
    return digest(dict(plan=PLAN, sdpa=hashfile(SNAP/'sha256.txt'), e005=p.version(),
                       grid=[hashfile(HERE/f) for f in ('matrix.csv','industrial.csv')],
                       inputs=hashfile(p.LOCK)))


def verify_entry(x, k):
    ids = x['selected']
    require(len(ids) == k and ids == sorted(set(ids)) and 0 <= ids[0] <= ids[-1] < 576,
            'invalid visual index list')
    if k != 576:
        require(sorted(x['selection_order']) == ids, 'order/selection mismatch')
    require(x['layer_lengths'] == [37+k]*28 and x['kv_shape'] == [1, 4, 37+k, 128]
            and x['kv_bytes'] == 28*2*4*(37+k)*128*2, 'entry length or KV drift')
    import math
    require(len(x['position_hash']) == 64 and x['generated_ids'][0] == x['first_id']
            and x['nt'] == len(x['generated_ids']) and 1 <= x['nt'] <= 32
            and math.isfinite(x['s']) and x['s'] == x['yes'] - x['no'], 'invalid readout')


def check_image(s):
    from PIL import Image
    import io
    raw = Path(s['image_path']).read_bytes()
    require(sha(raw) == s['sha256'], f"image bytes {s['id']}")
    with Image.open(io.BytesIO(raw)) as im:
        image = im.convert('RGB')
    require(list(image.size) == s['size'] and sha(image.tobytes()) == s['pixel_sha'],
            f"decoded pixels {s['id']}")
    return image


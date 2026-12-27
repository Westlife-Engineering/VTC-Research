"""Reconstruct Real-IAD object IDs before accessing any rasters."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import os

PROJECTS = Path(os.environ["IED_EXP"]).parents[2] if "IED_EXP" in os.environ else Path(__file__).resolve().parents[4]
P0 = PROJECTS / 'fourier-anomaly-detection/experiments/E001-resolution-sensitivity'
S0 = PROJECTS / 'efficient-industrial-vtc/experiments/E003-real-iad-scorer'
sys.path[:0] = [str(P0), str(S0)]
from fad.audit_sources import real_annotations, REAL_REVISION
from fad.audit import ranked_groups, assignments
from fad.data import file_sha256, rgb_sha256, decode_rgb
from s0.manifest import hash_order


def assign_roles(groups, categories, seed):
    """E003 realiad.freeze.assign_roles, restricted to single-object components."""
    order = lambda domain: lambda x: hash_order(seed, domain, x)
    ordered = sorted(categories, key=order('category'))
    assert len(ordered) == 30
    keys = sorted(groups, key=order('object'))
    a, b = len(keys)*8//10, len(keys)*9//10
    train, cal, dev = keys[:a], keys[a:b], sorted(keys[b:], key=order('development'))
    bank = sorted((k for k in train if all(v['visibility']=='normal' for v in groups[k])),
                  key=order('bank'))[:32]
    for key, views in groups.items():
        role = ('bank' if key in bank else 'train' if key in train else 'calibration' if key in cal
                else 'design' if key in dev[:len(dev)//2] else 'confirmation')
        for view in views:
            view['role'] = role
    return ordered[:24], ordered[24:]

ROOT = Path.home() / 'vtc-assets/datasets/industrial/Real-IAD'
IMAGES = ROOT / 'realiad_1024'
PRODUCTS = ('bottle_cap', 'usb_adaptor')
HELD = {'eraser', 'mint', 'usb', 'regulator', 'rolled_strip_base', 'transistor1'}


def identities(product):
    assert product in PRODUCTS
    annotations = ROOT / 'realiad_jsons'
    path = annotations / (product + '.json')
    views, _, n = real_annotations(path.read_bytes(), product, IMAGES)
    grouped = defaultdict(list)
    for v in views.values():
        v['object_id'] = v['group'].removeprefix('real/')
        v['visibility'] = 'normal' if v['object_code']=='OK' else ('visible' if v['label'] else 'invisible')
        grouped[v['object_id']].append(v)
    # The only cross-object duplicate in the release audit connects battery classes.
    assert n == len(grouped)
    _, held = assign_roles(grouped, [p.stem for p in annotations.glob('*.json')], seed=42)
    assert set(held) == HELD
    return list(views.values())


def normal_support(views):
    valid = [[r] for r in views if r['official_pool']=='train' and r['camera']=='C1']
    assert all(r['object_code']=='OK' for [r] in valid)
    (key, ranked), = ranked_groups(valid).items()
    for role, (rank, digest, [row]) in assignments(key, ranked):
        yield dict(row, p0_role=role, p0_rank=rank, p0_digest=digest)


def fingerprint(row):
    assert row['role'] != 'confirmation'
    path = IMAGES / row['image_member']
    raw = path.read_bytes()
    image, _ = decode_rgb(raw, (1024,1024), 'JPEG')
    return dict(path=str(path), file_sha256=sha256(raw).hexdigest(), rgb_sha256=rgb_sha256(image))


if __name__ == '__main__':
    for product in PRODUCTS:
        views = identities(product)
        supports = list(normal_support(views))
        print(product, len(views), Counter((r['p0_role'],r['role']) for r in supports))
        for r in supports:
            if r['p0_role'].startswith('ref') and r['role'] in {'train','design','bank'}:
                print(json.dumps(dict(fingerprint(r), p0=r['p0_role'], s0=r['role'])))

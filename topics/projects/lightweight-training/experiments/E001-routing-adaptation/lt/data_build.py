"""Make balanced Real-IAD 1/2-shot, per-camera diagnostic panels on gpu41."""
import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from string import ascii_uppercase

from PIL import Image

from .data import load_image, read_member

ROOT = Path.home() / 'vtc-runs/efficient-industrial-vtc'
DATA = ROOT / 'E003/real-s0/data'
LOCK = '3635c7f0c9255b3b1e0087c3b65d452e2e3b167b0387df11bfd7a6947b6a9abf'
REV = '6713deac4c5fb286c2139b2d674258a25af5ddde'
FOURIER = (Path(__file__).resolve().parents[4] /
           'fourier-anomaly-detection/experiments/E003-recursive-routing/configs/split/lock.json')
SEED = 42
CAMERAS = ['C1', 'C2', 'C3', 'C4', 'C5']
TYPES = dict(AK='Pit', BX='Deformation', CH='Abrasion', HS='Scratch',
             PS='Damage', QS='Missing parts', YW='Foreign objects', ZW='Contamination')
LOC = {'upper-left': 'Upper left', 'upper-right': 'Upper right',
       'lower-left': 'Lower left', 'lower-right': 'Lower right'}
NONE = 'no-visible-defect'
NEG = {NONE: 'No visible defect'}
STEMS = {
    'train': dict(vis='Is any defect visible in the inspection image?',
                  type='What type of defect, if any, is visible in the inspection image?',
                  loc='Which quadrant contains most of the visible defect, if any?',
                  binding='Which description matches the visible defect and its main quadrant, if any?'),
    'design': dict(vis='Can you see a defect in this view of the inspected item?',
                   type='Choose the defect category shown in this view, or indicate none is visible.',
                   loc='Where in this view is the largest part of the defect, if one is visible?',
                   binding='Select the correct defect type and main image quadrant for this view, or indicate none is visible.'),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def key(*parts):
    return sha256('/'.join(map(str, (SEED, *parts))).encode()).hexdigest()


def verify(path, digest):
    require(sha256(path.read_bytes()).hexdigest() == digest, path)


def external_hashes():
    inventory = ROOT / 'mmad/audit/image_inventory.jsonl'
    verify(inventory, '2af14a8e4cbba4d6a4723ec67002193800e883fb63c85320bfa4be465db2debd')
    source = {json.loads(line)['sha256'] for line in inventory.read_bytes().splitlines()}
    verify(FOURIER, 'f5b8a9cf714217b91d8785e3502b909f80a236503e2044a1b4fc9e137fe6147c')
    lock = json.loads(FOURIER.read_bytes())
    pixels = set()
    for stem in ('support', 'calibration', 'scale', 'latency_warm', 'A', 'B'):
        path = Path(lock['manifest_dir']) / (stem + '.jsonl')
        verify(path, lock['files'][path.name]['sha256'])
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                source.add(row['sha256'])
                pixels.add(row['pixel_sha'])
    require(len(pixels) == 14633, 'incomplete external inventories')
    return source, pixels


def pools():
    verify(DATA / 'lock.json', LOCK)
    lock = json.loads((DATA / 'lock.json').read_bytes())
    require(lock['dataset_revision'] == REV, 'wrong revision')
    for file in ('catalog.jsonl', 'catalog-design.jsonl', 'splits.json', 'sources.json'):
        verify(DATA / file, lock['files'][file])
    verify(DATA.parent / 'assets/verified.json', '5b91a2f3773055f88234a52d2a2b720a8b9b7fbe510a42eb642ec707fc3e768f')
    old = set(json.loads((DATA / 'splits.json').read_bytes())['train'])
    source, external_rgb = external_hashes()
    groups = defaultdict(dict)
    omit = set()
    ownership = {}
    with (DATA / 'catalog.jsonl').open() as stream:
        for line in stream:
            r = json.loads(line)
            g, role = r['group_id'], r['role']
            for field in ('object_id', 'source_sha256', 'rgb_sha256'):
                if r[field] is not None:
                    prev = ownership.setdefault((field, r[field]), (g, role))
                    require(prev == (g, role), 'cross-group identity')
            if role not in ('train', 'design', 'bank'):
                continue
            require(r['category'] in lock['training_categories'], 'category outside training')
            require(r['source_sha256'] not in source, 'external source overlap')
            if r['view_id'] in old:
                require(role == 'train', 'S0 split mismatch')
                omit.add(g)
            require(r['camera'] not in groups[g] and r['object_id'] == g, 'ambiguous object')
            groups[g][r['camera']] = r
    require(len(omit) == len(old) == 4096, 'incomplete S0 exclusion')
    with (DATA / 'catalog-design.jsonl').open() as stream:
        for line in stream:
            r = json.loads(line)
            require(r['role'] == 'design' and groups[r['group_id']][r['camera']] == r, 'design mismatch')
    supports = defaultdict(list)
    for g, views in groups.items():
        require(sorted(views) == CAMERAS and len({v['capture_timestamp'] for v in views.values()}) == 1, g)
        first = views['C1']
        if g in omit or any('filename_code' in v for v in views.values()):
            omit.add(g)
        elif first['role'] in ('train', 'bank') and all(v['visibility'] == 'normal' for v in views.values()):
            supports[first['role'], first['category']].append(g)
    for (_, cat), ids in supports.items():
        ids.sort(key=lambda g: key(cat, g))
        require(len(ids) >= 2, 'not enough supports')
        del ids[2:]
        omit.update(ids)
    require(len(supports) == 48, 'missing category support')
    print('catalog, S0, MMAD file hashes and Fourier manifests checked', flush=True)
    return groups, omit, supports, external_rgb


def uri(r, kind='image'):
    digest = r['source_sha256' if kind == 'image' else 'mask_sha256']
    return f"zip://{r['archive_path']}!{r[kind + '_member']}#{digest}"


def mask_counts(r):
    with Image.open(BytesIO(read_member(uri(r, 'mask')))) as im:
        require(im.mode in ('1', 'L') and im.size == (1024, 1024) and im.format == 'PNG', 'mask format')
        counts = [512**2 - im.crop((x, y, x+512, y+512)).histogram()[0]
                  for y in (0, 512) for x in (0, 512)]
    require(sum(counts) == r['mask_pixels'] > 0, 'invalid mask')
    return counts


def labels(r, views):
    code, obj = r['official_view_code'], r['object_defect_code']
    require(r['visibility_evidence'] and r['visibility'] in ('normal', 'visible', 'invisible'), 'excluded')
    if r['visibility'] == 'visible':
        require(code == obj and TYPES[code].lower() == r['defect_type'], 'ambiguous type')
        counts = mask_counts(r)
        if max(counts) * 5 < sum(counts) * 3:
            return None
        return code, list(LOC)[counts.index(max(counts))], counts, None
    require(code == 'OK' and not r['mask_member'] and not r['mask_sha256'], 'invalid negative')
    sibling = None
    if r['visibility'] == 'invisible':
        require(obj in TYPES, 'not an abnormal object')
        pos = next(v for v in views.values() if v['visibility'] == 'visible')
        require(pos['object_id'] == r['object_id'], 'wrong sibling')
        mask_counts(pos)
        sibling = pos['view_id']
    else:
        require(obj == 'OK', 'not a normal object')
    return NONE, NONE, [], sibling


def render(row, kind, choices, order, truth):
    ids = dict(zip(ascii_uppercase, order))
    menu = {letter: choices[item] for letter, item in ids.items()}
    target = order.index(truth)
    lines = [STEMS[row['role']][kind], *(f'{k}. {v}' for k, v in menu.items()),
             'Answer with one option letter only.']
    row['questions'][kind] = dict(question_id=key('v1', row['view_id'], kind),
                                  prompt='\n'.join(lines), letters=list(ids), target=target,
                                  answer=ascii_uppercase[target], option_ids=ids,
                                  options=menu, semantic_answer=truth)


def questions(pos, neg, counts):
    code, loc = pos['code'], pos['loc']
    ident = pos['view_id']
    for row in (pos, neg):
        for kind, menu, truth in [('vis', dict(Yes='Yes', No='No'), 'Yes' if row is pos else 'No'),
                                  ('type', TYPES | NEG, row['code']), ('loc', LOC | NEG, row['loc'])]:
            token = row['view_id']
            target = min(range(len(menu)), key=lambda i: (
                counts[kind, i], counts[kind, truth, i], key(kind, token, i)))
            counts[kind, target] += 1
            counts[kind, truth, target] += 1
            order = sorted(menu.keys() - {truth}, key=lambda t: key(kind, token, t))
            order.insert(target, truth)
            render(row, kind, menu, order, truth)
    # Exactly the same five options on one positive and one negative image.
    alt = min(TYPES.keys() - {code}, key=lambda t: key(ident, t))
    other = min(LOC.keys() - {loc}, key=lambda t: key(ident, t))
    menu = {f'{t}@{q}': f'{TYPES[t]} in the {LOC[q].lower()}'
            for t in (code, alt) for q in (loc, other)} | NEG
    correct = f'{code}@{loc}'
    order = sorted(menu.keys() - {NONE, correct}, key=lambda x: key(ident, x))
    slots = sorted(range(5), key=lambda i: (counts['binding', i], key(ident, i)))[:2]
    for slot, item in sorted(zip(slots, [correct, NONE])):
        order.insert(slot, item)
        counts['binding', slot] += 1
    render(pos, 'binding', menu, order, correct)
    render(neg, 'binding', menu, order, NONE)


def make_row(r, groups, supports, seen, external_rgb, facts):
    code, loc, counts, sibling = facts
    bank = 'train' if r['role'] == 'train' else 'bank'
    refs = [groups[g][r['camera']] for g in supports[bank, r['category']]]
    for v in [r, *refs]:
        if v['view_id'] in seen:
            continue
        raw = load_image(uri(v)).tobytes()
        require(sha256(b'1024x1024\n' + raw).hexdigest() == v['rgb_sha256'], 'RGB mismatch')
        require(sha256(raw).hexdigest() not in external_rgb, 'external RGB overlap')
        seen.add(v['view_id'])
    out = {k: r[k] for k in ('group_id', 'object_id', 'view_id', 'category', 'camera',
                              'visibility', 'role', 'official_split', 'rgb_sha256', 'mask_sha256')}
    out.update(seed=SEED, scope='per-camera', image=uri(r), image_sha256=r['source_sha256'],
               supports=[uri(v) for v in refs], support_sha256s=[v['source_sha256'] for v in refs],
               support_group_ids=[v['group_id'] for v in refs], support_view_ids=[v['view_id'] for v in refs],
               support_role=bank, mask_pixels=r['mask_pixels'] or 0, quadrant_counts=counts,
               positive_sibling=sibling, code=code, loc=loc, questions={}, version='lt-real-v1')
    return out


def write(out, name, rows):
    blob = ''.join(json.dumps(r, separators=(',', ':')) + '\n' for r in rows).encode()
    path = out / (name + '.jsonl')
    if path.exists():
        require(blob == path.read_bytes(), f'refusing to overwrite {path}')
    else:
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(blob)
        tmp.rename(path)
    digest = sha256(blob).hexdigest()
    verify(path, digest)
    print(name, len(rows), len(blob), digest, flush=True)


PANELS = [('warm', 768), ('tune', 384), ('dev1', 192), ('dev2', 192)]


def sample(out, panels, groups, omit, supports, external_rgb, *, reserved_invisible=None):
    buckets = defaultdict(lambda: defaultdict(list))
    for g, views in groups.items():
        if g in omit:
            continue
        for v in views.values():
            role, vis = v['role'], v['visibility']
            if role not in STEMS or vis == 'excluded':
                continue
            if reserved_invisible is not None and (g in reserved_invisible) != (vis == 'invisible'):
                continue
            area = v['mask_pixels'] or 0
            stratum = (v['category'], v['camera'], 0 if not area else 1 if area <= 1048 else 2)
            buckets[role, vis][stratum].append(v)
    for part in buckets.values():
        for entries in part.values():
            entries.sort(key=lambda v: key('pick', v['view_id']))
    seen = set()
    skipped = Counter()
    for name, size in panels:
        role = 'design' if name.startswith('dev') else 'train'
        counts = Counter()
        rows = []

        def draw(vis):
            pool = buckets[role, vis]
            while pool:
                bucket = min(pool, key=lambda b: (counts[vis, b[0]], counts[vis, b[1]],
                                                   counts[vis, b[2]], key(name, vis, len(rows), *b)))
                cat, cam, area = bucket
                while pool[bucket]:
                    r = pool[bucket].pop()
                    g = r['group_id']
                    if g in omit:
                        continue
                    facts = labels(r, groups[g])
                    if facts is None:
                        skipped[name] += 1
                        continue
                    omit.add(g)
                    counts[vis, cat] += 1
                    counts[vis, cam] += 1
                    counts[vis, area] += 1
                    return make_row(r, groups, supports, seen, external_rgb, facts)
                del pool[bucket]
            raise ValueError(f'not enough {vis} in {role}')

        while len(rows) < size:
            batch = []
            for vis in ('invisible', 'normal'):
                neg, pos = draw(vis), draw('visible')
                questions(pos, neg, counts)
                batch.extend((pos, neg))
            rows.extend(sorted(batch, key=lambda r: key('shuffle', r['view_id'])))
            if name == 'warm' and len(rows) == 8:
                write(out, 'smoke', rows)
        write(out, name, rows)
    print('skipped ambiguous visible views', dict(skipped), 'unique images verified', len(seen))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--route', action='store_true', help='append separate routing supervision panel')
    args = parser.parse_args()
    sample(args.output, PANELS + ([('route', 768)] if args.route else []), *pools())

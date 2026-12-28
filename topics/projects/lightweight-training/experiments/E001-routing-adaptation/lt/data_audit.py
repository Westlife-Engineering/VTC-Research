"""Check frozen real panels against E002 labels and run a support near-duplicate screen."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .data import load_image, load_rows
from .data_build import DATA, LOCK, require, verify

ORIGINAL = (Path(__file__).resolve().parents[4] /
            'efficient-industrial-vtc/experiments/E002-defect-context/diagnostics/questions.py')


def e002_labels():
    spec = spec_from_file_location('e002_labels', ORIGINAL)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.labels


def validate_pairs(records):
    by_group = {r['group_id']: r for r in records}
    bundles = defaultdict(Counter)
    cameras = {}
    expected = Counter({('visible', 'invisible'): 2, ('invisible', 'visible'): 2,
                        ('normal', 'normal'): 4})
    for g, pair in by_group.items():
        left, right = pair['left'], pair['right']
        require(g == left['group_id'] == right['group_id'] and left['camera'] != right['camera'],
                'not two views of one object')
        mate = by_group[pair['permuted_group_id']]
        require(mate['group_id'] != g and mate['permuted_group_id'] == g and
                mate['bundle_id'] == pair['bundle_id'], 'not a within-bundle derangement')
        require(pair['relation'] == ('stable' if left['visibility'] == 'normal' else 'change'),
                'incorrect relation')
        condition = left['category'], left['camera'], right['camera'], left['questions']['vis']['prompt']
        require(cameras.setdefault(pair['bundle_id'], condition) == condition, 'condition drift')
        for side in ('left', 'right'):
            view = pair[side]
            require(view['visibility'] == mate[side]['visibility'] and
                    view['category'] == left['category'] and set(view['questions']) == {'vis'} and
                    view['questions']['vis']['prompt'] == condition[-1], 'unmatched controls')
        bundles[pair['bundle_id']][left['visibility'], right['visibility']] += 1
    require(all(cnt == expected for cnt in bundles.values()), 'shortcut in camera balance')


def inventory(path, paired=False):
    records = load_rows(path)
    if paired:
        validate_pairs(records)
    rows = [r[side] for r in records for side in ('left', 'right')] if paired else records
    stats = dict(groups=len(records), count=len(rows), sha256=sha256(path.read_bytes()).hexdigest(),
                 bytes=path.stat().st_size, questions=sum(len(r['questions']) for r in rows))
    for k in ('visibility', 'category', 'camera', 'code', 'loc', 'official_split'):
        stats[k] = Counter(r[k] if r[k] is not None else 'unavailable' for r in rows)
    stats['area_le_1048'] = sum(0 < r['mask_pixels'] <= 1048 for r in rows)
    stats['tiny'] = sum(0 < r['mask_pixels'] * 400 < 1024**2 for r in rows)
    stats['support_photos'] = [len({v for r in rows for v in r['support_view_ids'][:n]}) for n in (1, 2)]
    for kind in (('vis',) if paired else ('vis', 'type', 'loc', 'binding')):
        counts = Counter(r['questions'][kind]['answer'] for r in rows)
        require(max(counts.values()) - min(counts.values()) <= 1, 'answer imbalance')
        stats[kind + '_letters'] = counts
    return stats, rows


def check(directory):
    verify(DATA / 'lock.json', LOCK)
    lock = json.loads((DATA / 'lock.json').read_bytes())
    for path in ('catalog.jsonl', 'splits.json'):
        verify(DATA / path, lock['files'][path])
    old = json.loads((DATA / 'splits.json').read_bytes())
    old_ids = {role: {v.rsplit('/', 1)[0] for v in ids} for role, ids in old.items()}
    verify(ORIGINAL, '94643174695e6cbf480e33d46fe271f8ee796edbf639b0ab5eb5b8fc3d6bb6fc')
    labels = e002_labels()
    urls, panel, info, maps = {}, {}, {}, {}
    qids = set()
    names = ['warm', 'tune', 'dev1', 'dev2']
    if (directory / 'route.jsonl').is_file():
        names.append('route')
    if (directory / 'dev3.jsonl').is_file():
        names += ['dev3', 'pair_dev', 'pair_train']
    all_views = []
    for name in names:
        paired = name.startswith('pair_')
        stats, rows = inventory(directory / (name + '.jsonl'), paired)
        current = {r['group_id'] for r in rows}
        require(not current.intersection(panel), 'group reused across panels')
        all_views.extend(rows)
        info[name] = stats
        if name == 'warm':
            require(load_rows(directory / 'smoke.jsonl') == rows[:8], 'smoke mismatch')
        menu_counts = Counter()
        for r in rows:
            gid = r['group_id']
            require(gid == r['object_id'] and r['view_id'] not in urls, 'query collision')
            require(r['role'] == ('design' if 'dev' in name else 'train'), 'pool drift')
            panel[gid] = r
            urls[r['view_id']] = r['image']
            ids = tuple(r['support_group_ids'])
            require(len(ids) == len(set(ids)) == 2, 'two distinct supporters')
            require(maps.setdefault((r['role'], r['category']), ids) == ids, 'support drift')
            for v, u in zip(r['support_view_ids'], r['supports']):
                require(urls.setdefault(v, u) == u, 'reused ID with different photo')
            for q in r['questions'].values():
                require(q['question_id'] not in qids, 'question ID collision')
                qids.add(q['question_id'])
            if paired:
                continue
            binding = r['questions']['binding']
            menu_counts[binding['prompt']] += 1 if r['visibility'] == 'visible' else -1
        stats['s0_design_overlap_groups'] = len(current & old_ids['design'])
        require(not any(menu_counts.values()), 'unpaired binding menus')
    supports = {g for ids in maps.values() for g in ids}
    require(supports.isdisjoint(panel) and old_ids['train'].isdisjoint(supports | panel.keys()), 'support/S0')
    found = defaultdict(list)
    with (DATA / 'catalog.jsonl').open() as stream:
        for line in stream:
            r = json.loads(line)
            if r['group_id'] in panel or r['group_id'] in supports:
                found[r['group_id']].append(r)
    require(set(found) == panel.keys() | supports, 'missing groups')
    views = {r['view_id']: r for rows in found.values() for r in rows}
    for g in supports:
        require(len(found[g]) == 5 and all(r['visibility'] == 'normal' and r['official_view_code'] == 'OK'
                                         and r['mask_member'] is None for r in found[g]), 'non-normal support')
    thumbs = defaultdict(dict)
    earlier, pair_count, near = {}, 0, []
    for category in sorted({r['category'] for r in panel.values()}):
        rows = [r for r in all_views if r['category'] == category]
        with ZipFile(views[rows[0]['view_id']]['archive_path']) as archive:
            for r in rows:
                v = views[r['view_id']]
                require(all(r[k] == v[k] for k in ('visibility', 'group_id', 'camera', 'role', 'category')),
                        'metadata drift')
                mask = None
                if v['mask_member']:
                    raw = archive.read(v['mask_member'])
                    require(sha256(raw).hexdigest() == v['mask_sha256'], 'wrong original mask')
                    with Image.open(BytesIO(raw)) as im:
                        mask = np.asarray(im) > 0
                truth, missing, _ = labels(v, mask)
                for field, original in [('vis', 'binary'), ('type', 'type'), ('loc', 'location')]:
                    if field not in r['questions']:
                        continue
                    require(original not in missing and r['questions'][field]['semantic_answer'] == truth[original],
                            'truth differs from E002')
                for g, s in zip(r['support_group_ids'], r['support_view_ids']):
                    ref = views[s]
                    require(ref['group_id'] == g and ref['camera'] == v['camera'] and ref['category'] == category
                            and ref['role'] == ('train' if r['role'] == 'train' else 'bank'), 'support mismatch')
        for vid, uri in urls.items():
            v = views[vid]
            if v['category'] != category:
                continue
            require(uri.endswith('!' + v['image_member'] + '#' + v['source_sha256']), 'wrong URI')
            im = load_image(uri)
            require(sha256(b'1024x1024\n' + im.tobytes()).hexdigest() == v['rgb_sha256'], 'RGB drift')
            thumb = im.convert('L').resize((96, 96), Image.Resampling.BOX)
            thumbs[category][vid] = np.asarray(thumb, dtype=np.float32)
        distances = []
        for (left, x), (right, y) in combinations(thumbs.pop(category).items(), 2):
            if views[left]['group_id'] == views[right]['group_id']:
                continue
            err = float(np.linalg.norm(x - y) / 96)
            distances.append(err)
            if err <= 3:
                near.append(dict(left=left, right=right, rmse=err))
            require(err > 1.5, f'near duplicate {left} {right}')
        pair_count += len(distances)
        earlier[category] = min(distances)
    return dict(panels=info, distinct_questions=len(qids), distinct_images=len(urls), supports=len(supports),
                per_category_min_rmse=earlier, near_pairs_checked=pair_count, rmse_le_3=near, lock=LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    print(json.dumps(check(parser.parse_args().directory), sort_keys=True, indent=2))

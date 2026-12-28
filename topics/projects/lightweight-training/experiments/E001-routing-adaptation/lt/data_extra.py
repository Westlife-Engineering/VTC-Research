"""Extend the source panels with disjoint single-view and paired visibility cohorts."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from .data import load_rows
from .data_build import (CAMERAS, key, labels, make_row, mask_counts, pools, render,
                         require, sample, verify, write)

PARENT = {
    'warm': '4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632',
    'tune': '05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d',
    'route': '0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a',
    'dev1': '688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc',
    'dev2': 'b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6',
}


def bundles(groups, omit, role, count):
    """Two V/I, two I/V and four N/N per product-camera combination."""
    normal = defaultdict(list)
    abnormal = defaultdict(list)
    for gid, views in groups.items():
        if gid in omit or views['C1']['role'] != role:
            continue
        cat = views['C1']['category']
        if all(v['visibility'] == 'normal' for v in views.values()):
            normal[cat].append(gid)
            continue
        for a, b in combinations(CAMERAS, 2):
            x, y = views[a]['visibility'], views[b]['visibility']
            if {x, y} == {'visible', 'invisible'}:
                abnormal[cat, a, b, x == 'visible'].append(gid)

    by_cat, by_combo = Counter(), Counter()
    sets = []
    while len(sets) < count:
        candidates = [(cat, a, b) for cat, a, b, forward in abnormal if forward and
                      len(normal[cat]) >= 4 and len(abnormal[cat, a, b, forward]) >= 2 and
                      len(abnormal.get((cat, a, b, False), [])) >= 2]
        require(candidates, f'only {len(sets)} complete bundles in {role}')
        cat, a, b = min(candidates, key=lambda c: (
            by_cat[c[0]], by_combo[c[1:]], key('bundle', role, len(sets), *c)))
        bundle = key('bundle', role, len(sets), cat, a, b)
        ids = []
        for pool, n in [(abnormal[cat, a, b, True], 2), (abnormal[cat, a, b, False], 2),
                        (normal[cat], 4)]:
            ids += sorted(pool, key=lambda g: key(bundle, g))[:n]
        require(len(set(ids)) == 8 and not omit.intersection(ids), 'duplicate query group')
        omit.update(ids)
        sets.append((bundle, a, b, ids))
        by_cat[cat] += 1
        by_combo[a, b] += 1
        normal[cat] = [g for g in normal[cat] if g not in omit]
        for k in abnormal:
            if k[0] == cat:
                abnormal[k] = [g for g in abnormal[k] if g not in omit]
    return sets


def paired(groups, supports, external_rgb, sets):
    rows = []
    seen = set()
    for idx, (bundle, a, b, ids) in enumerate(sets):
        batch = []
        order = ['Yes', 'No'] if idx % 2 == 0 else ['No', 'Yes']
        for j, g in enumerate(ids):
            views = groups[g]
            data = dict(group_id=g, relation='change' if j < 4 else 'stable',
                        permuted_group_id=ids[j ^ 1], bundle_id=bundle, field='vis')
            for side, cam in [('left', a), ('right', b)]:
                v = views[cam]
                visible = v['visibility'] == 'visible'
                facts = labels(v, views)
                if facts is None:  # Visibility is still certain when the quadrant is not.
                    facts = v['official_view_code'], None, mask_counts(v), None
                row = make_row(v, groups, supports, seen, external_rgb, facts)
                render(row, 'vis', dict(Yes='Yes', No='No'), order, 'Yes' if visible else 'No')
                data[side] = row
            batch.append(data)
        rows.extend(sorted(batch, key=lambda r: key('permute-order', r['group_id'])))
    return rows


def extend(out, dev_bundles):
    groups, omit, supports, external_rgb = pools()
    for stem, digest in PARENT.items():
        path = out / (stem + '.jsonl')
        verify(path, digest)
        omit.update(r['group_id'] for r in load_rows(path))
    dev = bundles(groups, omit, 'design', dev_bundles)
    train = bundles(groups, omit, 'train', 96)
    # Reserve 96 independent invisible queries before exposed views can consume their groups.
    candidates = defaultdict(list)
    for g, views in groups.items():
        if g not in omit and views['C1']['role'] == 'design' and any(
                r['visibility'] == 'invisible' for r in views.values()):
            candidates[views['C1']['category']].append(g)
    ranks = [(i, key('dev3-invisible', cat), g) for cat, ids in candidates.items()
             for i, g in enumerate(sorted(ids, key=lambda g: key('dev3-invisible', g)))]
    reserved = {g for _, _, g in sorted(ranks)[:96]}
    require(len(reserved) == 96, 'insufficient independent invisible groups')
    sample(out, [('dev3', 384)], groups, omit, supports, external_rgb, reserved_invisible=reserved)
    for name, sets in [('pair_dev', dev), ('pair_train', train)]:
        write(out, name, paired(groups, supports, external_rgb, sets))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dev-bundles', type=int, default=18)
    args = parser.parse_args()
    extend(args.output, args.dev_bundles)

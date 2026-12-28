"""DScale5 CPU-only paired suffixes. No evaluation or publication."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from uuid import UUID

import networkx as nx

from . import scale_inventory as inv, scale_panels as sp, train_extension as base
from .data_build import key, load_image, uri
from .score_io import check

PREVIOUS = {
    'scale_new_2304': 'd5696f8f64b635c4aff9b0178cff3c516cd607a665d2842abcbff7935dc595b1',
    'scale_replay_2304': 'cd73ab2a6cc753b001183fc8e5f1e64d0c1a34961a7efea594ed2b0d2c092573',
    'scale_camera_2304': 'd0e8b55427f6193e30f5d54b664ff322386a2dd48ef012a5cf38c6e5d73e0e67',
}
NAMES = ('large_replay_3840', 'large_camera_3840', 'large_newnormal_3840')
EARLY, N = 3072, 3840


def read(path, n, digest):
    files = []
    rows, qs, meta = base.load_manifest(path, base.FIELDS, files, 2)
    check(files[0]['sha256'] == digest and meta['role'] == 'train'
          and len(rows) == meta['groups'] == meta['objects'] == n and len(qs) == n*4, 'manifest')
    return rows


def history(root):
    panels, groups, pools = inv.inventory(root)
    good = sp.load_facts(root, groups, pools, cached=True)
    a2 = panels['warm'] + panels['a2_extra']
    previous = {k: read(root/'manifests'/(k+'.jsonl'), 2304, d) for k, d in PREVIOUS.items()}
    sp.validate_alignment(previous, a2, pools['unused'])
    prefix = a2 + previous['scale_new_2304']
    reserved = {r['view_id'] for r in previous['scale_camera_2304']}
    check(len(prefix) == len({r['group_id'] for r in prefix}) == 5376, 'prefix')
    check(len(reserved) == 2304 and reserved.isdisjoint(r['view_id'] for r in prefix), 'past cameras')
    supports = {('train', r['category']): r['support_group_ids'] for r in a2}
    unused = pools['unused'] - {r['group_id'] for r in prefix}
    fresh = {g for g in unused if all(v['visibility'] == 'normal' for v in groups[g].values())}
    check(len(unused) == 4754 and len(fresh) == 4620, 'remaining train pool')
    options = strict_candidates(prefix, good, reserved)
    available = {route: Counter(prefix[i]['visibility'] for i in options if i % 3 == lane)
                 for lane, route in enumerate(inv.ROUTES)}
    capacity = dict(eligible=available, fresh=Counter(groups[g]['C1']['category'] for g in fresh),
                    unused=len(unused), excluded_cameras=len(reserved))
    print('capacity', json.dumps(capacity, sort_keys=True), flush=True)
    return prefix, groups, supports, good, fresh, reserved, options, capacity


def strict_candidates(prefix, good, reserved):
    choices = sp.candidates(prefix, good)
    return {i: eligible for i, pairs in choices.items()
            if (eligible := [p for p in pairs if p[0]['view_id'] not in reserved])}


def balanced(prefix, indices, n):
    """Minimize replay product and product-camera squared counts under route/status quotas."""
    check(n % 24 == 0, 'whole blocks')
    graph = nx.MultiDiGraph()
    graph.add_node('sink', demand=n)
    pools = defaultdict(list)
    for i in indices:
        r = prefix[i]
        pools[(i % 3, r['visibility']), (r['category'], r['camera'])].append(i)
    for lane in range(3):
        for state, k in sp.BLOCK.items():
            graph.add_node((lane, state), demand=-k*n//12)
    cells, products = Counter(), Counter()
    for (lane, cell), pool in sorted(pools.items()):
        graph.add_edge(lane, cell, capacity=len(pool))
        cells[cell] += len(pool)
        products[cell[0]] += len(pool)
    for cell, cap in sorted(cells.items()):
        for j in range(cap):
            graph.add_edge(cell, cell[0], capacity=1, weight=2*j+1)
    for cat, cap in sorted(products.items()):
        for j in range(cap):
            graph.add_edge(cat, 'sink', capacity=1, weight=30*(2*j+1))
    _, flow = nx.network_simplex(graph)
    picked = []
    for (lane, cell), pool in sorted(pools.items()):
        pool.sort(key=lambda i: key('large', n, i))
        picked.extend(pool[:flow[lane][cell][0]])
    check(len(set(picked)) == n, 'flow')
    return picked


def schedule(prefix, indices, segment):
    lanes = defaultdict(list)
    for i in sorted(indices, key=lambda i: key('large-order', segment, i)):
        lanes[i % 3, prefix[i]['visibility']].append(i)
    order = []
    for block in range(len(indices)//12):
        states = sorted(enumerate(('normal', 'visible', 'visible', 'invisible')),
                        key=lambda t: key('large-block', segment, block, t[0]))
        for j, (_, state) in enumerate(states*3):
            order.append(lanes[j % 3, state].pop())
    check(len(order) == len(indices), 'unused rows')
    return order


def assign(prefix, options):
    selected = balanced(prefix, options, N)
    first = balanced(prefix, selected, EARLY)
    tail = sorted(set(selected) - set(first))
    order = schedule(prefix, first, 0) + schedule(prefix, tail, 1)
    # Balance both the primary endpoint and the whole suffix within each product.
    by_cat = defaultdict(dict)
    for i in order:
        by_cat[prefix[i]['category']][i] = options[i]
    chosen = {}
    early = set(first)
    for cat, rows in sorted(by_cat.items()):
        graph = nx.MultiDiGraph()
        graph.add_node('sink', demand=len(rows))
        caps = Counter()
        for i, pairs in rows.items():
            graph.add_node(i, demand=-1)
            for v, _ in pairs:
                cam = v['camera']
                node = ('early', cam) if i in early else cam
                graph.add_edge(i, node, capacity=1, weight=int(key('large-cam', v['view_id'])[:5], 16) % 10)
                if i in early:
                    caps[node, cam] += 1
                caps[cam, 'sink'] += 1
        for (a, b), cap in caps.items():
            for j in range(cap):
                graph.add_edge(a, b, capacity=1, weight=10*(2*j+1))
        _, flow = nx.network_simplex(graph)
        for i, pairs in rows.items():
            node, = [c for c, value in flow[i].items() if value[0]]
            cam = node[1] if i in early else node
            chosen[i], = [p for p in pairs if p[0]['camera'] == cam]
    return order, chosen


def replace_normals(camera, fresh, groups, good):
    pool = defaultdict(list)
    for gid in sorted(fresh, key=lambda g: key('large-normal', g)):
        pool[groups[gid]['C1']['category']].append(gid)
    new = []
    for v, facts in camera:
        if v['visibility'] == 'normal':
            available = pool[v['category']]
            check(available, 'insufficient same-product normal objects')
            gid = available.pop()
            (v, facts), = [p for p in good[gid] if p[0]['camera'] == v['camera']]
        new.append((v, facts))
    return new


def verify_photos(queries, groups, supports):
    photos = {r['view_id']: r for r in queries}
    check(len(photos) == len(queries), 'query collision')
    for ids in supports.values():
        for g in ids:
            for r in groups[g].values():
                check(r['visibility'] == 'normal' and r['view_id'] not in photos, 'support collision')
                photos[r['view_id']] = r

    def verify(r):
        rgb = load_image(uri(r)).tobytes()
        check(sha256(b'1024x1024\n'+rgb).hexdigest() == r['rgb_sha256'], 'RGB')

    with ThreadPoolExecutor(max_workers=4) as workers:
        for j, _ in enumerate(workers.map(verify, photos.values()), 1):
            if j % 2048 == 0:
                print('verified JPEG and RGB', j, flush=True)
    return set(photos)


def validate(arms, prefix, fresh, reserved):
    replay, camera, normal = [arms[n] for n in NAMES]
    old = {r['group_id']: i for i, r in enumerate(prefix)}
    prior = reserved | {r['view_id'] for r in prefix}
    quota = {k: 2*v for k, v in sp.BLOCK.items()}
    for name, rows in arms.items():
        check(len(rows) == len({r['group_id'] for r in rows}) == N, name)
        if name != NAMES[0]:
            check(prior.isdisjoint(r['view_id'] for r in rows), 'previously exposed view')
        for j in range(0, N, 8):
            check(Counter(r['visibility'] for r in rows[j:j+8]) == quota, 'update')
        for j in range(0, N, 24):
            for lane in range(3):
                check(Counter(r['visibility'] for r in rows[j+lane:j+24:3]) == quota, 'route quota')
    for j, (r, a, b) in enumerate(zip(replay, camera, normal, strict=True)):
        i = old[r['group_id']]
        check(r == prefix[i] and i % 3 == j % 3, 'replay or route')
        check(all(r[k] == a[k] for k in ('group_id', 'category', 'visibility', 'code', 'support_group_ids'))
              and r['camera'] != a['camera'], 'camera change')
        for f in inv.FIELDS:
            left, right = r['questions'][f], a['questions'][f]
            check(left['prompt'] == right['prompt'] and left['option_ids'] == right['option_ids']
                  and (left['answer'] == right['answer']) == (left['semantic_answer'] == right['semantic_answer']),
                  'menu or answer')
        if a['visibility'] != 'normal':
            check(a == b, 'abnormal row drift')
            continue
        check(b['group_id'] in fresh and b['group_id'] not in old, 'normal isolation')
        for k in ('category', 'camera', 'visibility', 'code', 'loc', 'supports', 'support_group_ids',
                  'support_view_ids', 'support_sha256s'):
            check(a[k] == b[k], 'normal mismatch '+k)
        for f in base.FIELDS:
            q, u = a['questions'][f], b['questions'][f]
            check(q['question_id'] != u['question_id'] and dict(q, question_id=u['question_id']) == u,
                  'normal question drift')


def exposure(rows, expected_groups, expected_photos):
    d = sp.summarize(rows)
    d.update(exposures=len(rows), updates=len(rows)//8, labels=len(rows)*3,
             view_route_pairs=len({(r['view_id'], j % 3) for j, r in enumerate(rows)}))
    check(d['objects'] == expected_groups and d['images'] == expected_photos == d['view_route_pairs']
          and d['question_ids'] == expected_photos*3 and d['supports'] == 120 and d['support_groups'] == 24,
          'trajectory totals')
    for k in ('image_sha256', 'rgb_sha256', 'image'):
        check(len({r[k] for r in rows}) == expected_photos, 'duplicate image '+k)
    return d


def window(arms):
    return dict(arms={n: sp.summarize(rows) for n, rows in arms.items()},
                pairs={n+'--'+m: sp.same(arms[n], arms[m])
                       for i, n in enumerate(NAMES) for m in NAMES[i+1:]})


def build(root, out):
    check(__debug__ and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU with assertions')
    check(out.resolve().parent == (root/'scores').resolve() and not out.is_symlink()
          and out.name == 'large-views-'+str(UUID(out.name.removeprefix('large-views-')))
          and {p.name for p in out.iterdir()} <= {'build.log'}, 'empty dedicated audit directory only')
    prefix, groups, supports, good, fresh, reserved, options, capacity = history(root)
    order, chosen = assign(prefix, options)
    replay = [prefix[i] for i in order]
    camera = [chosen[i] for i in order]
    replacement = replace_normals(camera, fresh, groups, good)
    queries = ([groups[r['group_id']][r['camera']] for r in prefix] + [v for v, _ in camera]
               + [v for v, _ in replacement if v['visibility'] == 'normal'])
    seen = verify_photos(queries, groups, supports)
    check(len(seen) == 10416, 'photo count')
    arms = dict(zip(NAMES, [replay, sp.render(camera, groups, supports, replay, seen),
                            sp.render(replacement, groups, supports, replay, seen)]))
    validate(arms, prefix, fresh, reserved)
    unique = prefix + arms[NAMES[1]] + [r for r in arms[NAMES[2]] if r['visibility'] == 'normal']

    def confirm(row):
        sp.confirm(row, groups, supports)
        views = groups[row['group_id']]
        src = views[row['camera']]
        facts = base.labels(src, views)
        check(facts is not None and row['mask_sha256'] == src['mask_sha256']
              and (row['code'], row['loc'], row['quadrant_counts'], row['positive_sibling']) == facts
              and row['image'] == uri(src) and row['supports'] ==
              [uri(groups[g][row['camera']]) for g in row['support_group_ids']], 'source agreement')

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(confirm, unique))
    print('PNG and catalog verified', len(unique), flush=True)
    outputs = {}
    for name, rows in arms.items():
        path = out/(name+'.jsonl')
        data = base.wire(rows)
        with path.open('xb') as stream:
            stream.write(data)
        outputs[name] = sha256(data).hexdigest()
        check(path.read_bytes() == data and read(path, N, outputs[name]) == rows, 'readback')
        loaded, qs, _ = base.load_manifest(path, base.FIELDS, [], 1)
        check(len(loaded) == N and len(qs) == 4*N, '1-shot schema')
        print(name, outputs[name], flush=True)
    windows, trajectories = {}, {}
    for start, end in [(0, e) for e in range(768, N+1, 768)] + [(EARLY, N)]:
        part = {k: rows[start:end] for k, rows in arms.items()}
        stats = window(part)
        stats['routes'] = {route: window({k: rows[i::3] for k, rows in part.items()})
                           for i, route in enumerate(inv.ROUTES)}
        windows[f'{start}-{end}'] = stats
        if start == 0:
            trajectories[str(end)] = {
                k: exposure(prefix+rows, len(prefix)+(end//4 if k == NAMES[2] else 0),
                            len(prefix)+(end if k != NAMES[0] else 0)) for k, rows in part.items()}
    modules = ('large_views', 'scale_panels', 'scale_inventory', 'train_extension', 'selection_data',
               'tune_extension', 'data_build', 'score_io', 'data', 'text_audit')
    summary = dict(outputs=outputs, capacity=capacity, windows=windows, trajectories=trajectories,
                   python=sys.version, networkx=nx.__version__, revision=base.REV, catalog=base.CATALOG,
                   identity=base.S0, data_lock=inv.LOCK, train=inv.selection.LOCKS, reserved=inv.HOLD,
                   previous=PREVIOUS, mask_facts=sp.FACTS, checked_photos=len(seen),
                   sources={n: sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest()
                            for n in modules})
    data = (json.dumps(summary, sort_keys=True, indent=2)+'\n').encode()
    with (out/'summary.json').open('xb') as stream:
        stream.write(data)
    print('summary', sha256(data).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    build(Path(os.environ['LT_ROOT']), parser.parse_args().out)

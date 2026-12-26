"""Post-seal M-arm sensitivity to greedy tie order, never a replacement selector."""
from __future__ import annotations

from contextlib import ExitStack
from hashlib import sha256

import numpy as np

from aggregation.score import verify_count
from redistribution import joint
from signalops.audit import sparse_components
from signalops.pixels import sealed_predictions
from signalops.provenance import checked, digest, read
from signalops.score import components, visible_metrics
from signalops.windows import AREAS
from ties import geometry, orbit
from . import pixels
from .evaluate import _classes
from .pixels import require


def _packet(folder, roster, fold, cal, queries, gt, protocols, identities):
    """Bind only the accepted files needed for replay. Never open the FP32 maps."""
    proof = read(folder.parent/'accepted.json')
    require(proof == read(folder/'done.json') and proof['attempt'] == folder.name
            and proof['kind'] == 'quality' and proof['task'] == folder.parent.name,
            'expected active quality attempt')
    for name in ('request.json', 'seal.json', 'pixel.json'):
        checked(folder/name, proof['files'][name])
    seal, pixel = read(folder/'seal.json'), read(folder/'pixel.json')
    require(set(seal['files']) == {'pred.jsonl', 'grid.z'}
            and all(proof['files'][k] == v for k, v in seal['files'].items())
            and pixel['seal'] == proof['files']['seal.json'], 'wrong quality seal')
    req, predictions = sealed_predictions(folder)
    stage, methods = req['round'], req['methods']
    require(digest(['quality', req]) == proof['task'] and digest(req) == proof['request']
            and req['arm'] == 'M' and stage in ('A0', 'A1', 'A2', 'B', 'C') and stage[0] == fold
            and protocols.setdefault(stage, req['protocol']) == req['protocol'], 'wrong task or protocol')
    require(1 <= len(methods) <= 6 and len(set(methods)) == len(methods)
            and methods == seal['methods'] and seal['support'] == len(cal)
            and seal['queries'] == pixel['n'] == len(queries) and pixel['gt'] == gt
            and pixel['tiny'] == sum(roster[u]['tiny'] for u in queries), 'wrong packet or mask roster')
    for role, ids in (('support', cal), ('queries', queries)):
        require([k['uid'] for k in req[role]] == ids, 'wrong role or UID order')
        for key in req[role]:
            uid = key['uid']
            row = roster[uid]
            require(all(row[k] == key[k] for k in ('width', 'height', 'sha256'))
                    and identities.setdefault(uid, key) == key, 'inconsistent source or effective frame')
            if 'frame' in row:
                pixels._validate_rgb(key, row, row['frame'], 'M')
    entries = {}
    offset = 0
    for uid, pred in zip(queries, predictions[len(cal):], strict=True):
        require(set(pred['methods']) == set(methods), 'wrong methods')
        for method in methods:
            entry = pred['methods'][method]
            start, length = entry['integrals']
            require(type(start) is int and type(length) is int and start == offset and length > 0,
                    'noncontiguous grid record')
            offset += length
        if roster[uid]['tiny']:
            entries[uid] = pred['methods']
    require(offset == (folder/'grid.z').stat().st_size, 'unexpected grid length')
    return methods, entries, pixel['regions']


def _pair(uid, w, h, stream, entry):
    require([(r[0], r[1]) for r in entry['windows']] == list(AREAS)
            and AREAS[0] == (10, 10) and type(entry['empty']) is bool, 'wrong transfer grid')
    primary = entry['windows'][0]
    require(len(primary) == 11 and all(type(k) is int for k in primary[:7]+primary[9:]),
            'invalid primary window record')
    # Replay both integer mass terms and the exact original tie keys against
    # the sealed coordinates, densities and numbers of tied choices.
    pair = joint.decode(stream, uid, w, h, entry)
    choices = orbit.build(pair)
    desc = choices.describe()
    require(choices.contains(*pair._greedy_indices) and desc['first'] == primary[9]
            and (desc['ordered'] > 1) == (max(primary[9:]) > 1), 'wrong original tie counts')
    return pair, choices


def _image(uid, row, sources):
    w, h = row['width'], row['height']
    # Enumerate without masks. Retain only this image across the scoring join.
    selections, locations = {}, []
    for method, (stream, records) in sources.items():
        entry = records[uid][method]
        selections[method] = _pair(uid, w, h, stream, entry)
        locations.append(entry['windows'][0][2:7])

    mask = pixels._mask(row)
    # The main evaluator uses connected components and cropped integral counts.
    native = components(mask)
    scores, original, _ = visible_metrics(native, locations)
    # Independently label the sparse pixel graph, then count each domain in
    # every grid window. verify_count also checks direct point inclusion.
    parts = []
    for x, y in sparse_components(mask):
        counts, size, _, _ = verify_count(w, h, x, y)
        parts.append(joint.Component(w, h, size, counts))
    parts = tuple(parts)
    n = len(parts)
    require(n and [p.pixels for p in parts] == [v['pixels'] for v, _ in native]
            and sum(p.pixels for p in parts) == row['pixels'], 'wrong domain count or order')
    coverage, miss, ceiling = geometry.matrices(w, h, parts)
    # Every legal ordered pair has the same probability here. This reference is
    # distinct from the conditional tie distribution used for a fixed heatmap.
    legal = int(geometry._legal(w, h).sum())
    random_coverage = int(coverage.sum(dtype=np.int64)) / (legal*n)
    random_miss = int(miss.sum(dtype=np.int64)) / legal
    require(0 <= random_coverage <= ceiling/n <= 1 and 0 <= random_miss <= 1, 'geometry bounds')
    rows = []
    for k, (method, (pair, choices)) in enumerate(selections.items()):
        selected = pair._greedy_indices
        require(np.array_equal(geometry.hits(parts, *selected), original[k])
                and int(coverage[selected])/n == scores['coverage'][k]
                and bool(miss[selected]) == scores['miss'][k], 'original greedy metrics disagree')
        stats = choices.score(coverage, miss)
        desc = choices.describe()
        require(stats['lo'] <= coverage[selected] <= stats['hi'] <= n
                and stats['miss_lo'] <= miss[selected] <= stats['miss_hi']
                and stats['lo']-1.e-12 <= stats['expected'] <= stats['hi']+1.e-12
                and stats['miss_lo'] <= stats['miss_expected'] <= stats['miss_hi'], 'invalid tie bounds')
        rows.append(dict(uid=uid, method=method, coverage=float(scores['coverage'][k]),
                         miss=int(scores['miss'][k]), expected_coverage=stats['expected']/n,
                         expected_miss=stats['miss_expected'], min_coverage=stats['lo']/n,
                         max_coverage=stats['hi']/n, min_miss=stats['miss_lo'], max_miss=stats['miss_hi'],
                         random_coverage=random_coverage, random_miss=random_miss, ceiling=ceiling/n,
                         domains=n, first=desc['first'], ordered=desc['ordered'], unordered=desc['unordered'],
                         ambiguous=desc['ordered'] > 1))
    return rows


def audit(folders, roster, methods) -> list[dict]:
    """Audit a class of accepted M packets. Each requested method must occur once."""
    methods = tuple(methods)
    require(__debug__ and methods and len(methods) == len(set(methods)), 'expected distinct methods')
    (_, _, fold), cal, queries = _classes(roster)
    gt = sha256()
    for uid in queries:
        row = roster[uid]
        require(row['tiny'] == (0 < 400*row['pixels'] < row['height']*row['width']), 'wrong tiny role')
        gt.update(f"{uid}/{row['mask_sha']}/{row['pixels']}\n".encode())
    identities, protocols, packets = {}, {}, {}
    totals = set()
    with ExitStack() as stack:
        for folder in folders:
            names, records, regions = _packet(folder, roster, fold, cal, queries, gt.hexdigest(),
                                              protocols, identities)
            totals.add(regions)
            selected = set(methods).intersection(names)
            require(not selected.intersection(packets), 'duplicate method across packets')
            if selected:
                stream = stack.enter_context((folder/'grid.z').open('rb'))
                packets.update({m: (stream, records) for m in selected})
        require(set(packets) == set(methods), 'missing requested methods')
        sources = {m: packets[m] for m in methods}
        rows = []
        domains = 0
        for uid in queries:
            if roster[uid]['tiny']:
                batch = _image(uid, roster[uid], sources)
                domains += batch[0]['domains']
                rows.extend(batch)
        require(totals == {domains}, 'domain denominator differs from accepted packets')
    return rows

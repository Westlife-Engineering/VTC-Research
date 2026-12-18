"""P21g CPU attribution of tied average precision to single-pair exchanges."""

from argparse import ArgumentParser
from dataclasses import dataclass
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'exact_exchange'))
import ee_compute as ee
from authority import AUTH, END, GUARD, SOURCE as AUTHORITY_SOURCE, allocate
from common6 import PLAN, R, digest, hashfile, keyset, load, put, require, run_dir


TAG = 'exchange-precision-KSDD2'
P21F_STAMP = '3890d0441dd30b39cfc3be7053a715c90cfeb5c5e5b68118e9c2b9ad22b91a82'
P21F_RECEIPT = 'fcf7ced29e22a3abd8646d6a1c9367504a180e55c704b48f02deb0ca22bcd579'
CHANNELS = ('high_L', 'high_U', 'low_L', 'low_U', 'whole_W')
CHANNEL_COORDS = ((0, 0), (1, 0), (0, 1), (1, 1), (2, 2))
COMPARISONS = ('high_U-L', 'low_L-U', 'whole_W-W0', 'whole_W-L', 'whole_W-U')
TERMS = ('entering', 'leaving', 'direct', 'retained')
ACTORS = ('original_high', 'original_low')
FLAGS = ee.se.NAMES
MODES = ee.ss.MODES
TOL = ee.ss.TOL
BLOCK = 2048
GLOBALS = ('truth', 'y', 'singleton', 'bands', 'ranks', 'gate', 'ap192', 'assignment',
           'matching', 'index', 'prior', 'control', 'source_route', 'directions')
PIECE = ('scores', 'metrics', 'margins', 'flags', 'lost', 'precision_flags', 'precision_lost',
         'ap_terms', 'intermediate_ap', 'order_average')
CURRENT = None


@dataclass(frozen=True)
class Inputs:
    arrays: dict
    queries: list
    directions: tuple
    native_root: Path = None
    native_receipt: dict = None
    p21d_receipt: str = None
    score_bank: np.ndarray = None


def close(actual, expected, description):
    error = float(np.max(np.abs(actual - expected), initial=0))
    require(error <= TOL, f'{description}: max error {error:.17g}')
    return error


def signed_ap(array):
    """On a channel and value axis, return high U-L, low L-U, and whole W."""
    high = array[..., 1, :] - array[..., 0, :]
    low = array[..., 2, :] - array[..., 3, :]
    return np.stack((high, low, array[..., 4, :]), axis=-2)


class Ranking:
    """Initial tie counts for an arm and region, with inclusive score thresholds."""

    def __init__(self, labels, score, member):
        pos_id = np.flatnonzero(member & labels)
        all_score = score[member]
        self.positive = score[pos_id]
        self.pos_sorted = np.sort(self.positive)
        self.neg_sorted = np.sort(score[member & ~labels])
        self.all_sorted = np.sort(all_score)
        self.np = len(self.positive)
        self.nn = len(self.neg_sorted)
        require(self.np > 0 and self.nn > 0, 'original region needs both classes')
        self.position = np.full(len(labels), -1, dtype=np.int32)
        self.position[pos_id] = np.arange(self.np)
        self.pos_seen, self.total_seen = self.counts(self.positive)
        self.precision = self.pos_seen / self.total_seen
        self.ap = self.precision.mean()
        self.twice_wins = self.wins(self.positive, True).sum(dtype=np.int64)
        self.auc = self.twice_wins / (2 * self.np * self.nn)

    def counts(self, thresholds):
        return tuple((len(ranks) - np.searchsorted(ranks, thresholds, side='left')).astype(np.int16)
                     for ranks in (self.pos_sorted, self.all_sorted))

    def wins(self, score, positive):
        """Twice the wins against the opposite class, with half credit for ties."""
        opposite = self.neg_sorted if positive else self.pos_sorted
        through = np.searchsorted(opposite, score, side='left')
        through = through + np.searchsorted(opposite, score, side='right')
        return through if positive else 2 * len(opposite) - through


def rank_shift(threshold, before, after, actor):
    """Change in counts at an inclusive score threshold from one image edit."""
    return (np.greater_equal(after[:, actor, None], threshold).astype(np.int16)
            - np.greater_equal(before[:, actor, None], threshold))


def changed_precision(pos_seen, total_seen, shift, positive):
    # A score whose image left can have an empty block. It contributes nothing.
    return (pos_seen + shift if positive else pos_seen) / np.maximum(total_seen + shift, 1)


def exchange(ranking, actors, before, after, positive):
    """Exact AP, AUROC, endpoint accounting, and both real intermediate APs.

    Before and after are two columns aligned to the original high and low
    actors. A missing actor is represented by a score of negative infinity.
    A batch contains either two negatives or two positives on every row.
    """
    row = np.arange(len(actors))
    old_present = np.isfinite(before)
    new_present = np.isfinite(after)
    old_pos = ranking.position[actors]
    n_change = new_present.astype(np.int16) - old_present
    require(np.all(n_change.sum(axis=1) == 0), 'the final swap must preserve label counts')
    twice = ranking.twice_wins + ((ranking.wins(after, positive) * new_present
                                  - ranking.wins(before, positive) * old_present).sum(axis=1))
    auc = twice / (2 * ranking.np * ranking.nn)
    high = rank_shift(ranking.positive, before, after, 0)
    low = rank_shift(ranking.positive, before, after, 1)

    if positive:
        require(np.array_equal(old_pos >= 0, old_present), 'original positive membership')
        leaving = (ranking.precision[old_pos] * old_present).sum(axis=1)
        new_ps, new_all = ranking.counts(after)
        new_high = rank_shift(after, before, after, 0)
        new_low = rank_shift(after, before, after, 1)
    else:
        leaving = np.zeros(len(actors))

    def apply(shift, active):
        precision = changed_precision(ranking.pos_seen, ranking.total_seen, shift, positive)
        if not positive:
            return precision, np.zeros(len(actors)), ranking.np
        selected = old_present & active
        for actor in range(2):
            rows = row[selected[:, actor]]
            precision[rows, old_pos[rows, actor]] = 0.
        new_shift = new_high * active[0] + new_low * active[1]
        added = changed_precision(new_ps, new_all, new_shift, True)
        entering = (added * (new_present & active)).sum(axis=1)
        n_pos = ranking.np + (n_change * active).sum(axis=1)
        require(np.all(n_pos > 0), 'intermediate region must contain positives')
        return precision, entering, n_pos

    p_h, in_h, n_h = apply(high, (True, False))
    p_l, in_l, n_l = apply(low, (False, True))
    p_final, entering, n_final = apply(high + low, (True, True))
    ap = (p_final.sum(axis=1) + entering) / n_final
    intermediate = np.stack(((p_h.sum(axis=1) + in_h) / n_h,
                             (p_l.sum(axis=1) + in_l) / n_l), axis=-1)

    retained = p_final - ranking.precision
    if positive:
        for actor in range(2):
            rows = row[old_present[:, actor]]
            retained[rows, old_pos[rows, actor]] = 0.
    terms = np.stack((entering, leaving, entering - leaving, retained.sum(axis=1)), axis=-1)
    terms /= ranking.np
    return ap, auc, terms, intermediate


def calculate(y, gate, scores, assignment):
    """Calculate the independently ranked metrics and AP attribution for one direction."""
    require(np.all((y == 0) | (y == 1)), "binary labels")
    y = np.asarray(y, dtype=bool)
    gate = np.asarray(gate, dtype=bool)
    require(assignment.ndim == 2 and assignment.shape[1] == 2
            and (assignment[0] == -1).all(), 'requested routes must start from the original')
    actors = assignment[1:]
    require(np.all(actors >= 0) and np.all(gate[actors[:, 0]])
            and not np.any(gate[actors[:, 1]]) and np.all(y[actors[:, 0]] == y[actors[:, 1]]),
            'swap gate and binary label alignment')
    shape = (len(assignment), len(MODES))
    metrics = np.empty((*shape, 3, 3, 2))
    terms = np.zeros((*shape, len(CHANNELS), len(TERMS)))
    intermediate = np.empty((*shape, len(CHANNELS), len(ACTORS)))
    mask = (gate, ~gate, np.ones_like(gate))
    require(np.isfinite(scores).all() and len(y) <= np.iinfo(np.int16).max - 2,
            'finite scores and bounded count representation')
    partitions = [np.flatnonzero(y[actors[:, 0]] == label) for label in (False, True)]

    for m, (left, right) in enumerate(scores.swapaxes(-2, -1)):
        switched = np.where(gate, right, left)
        reading = (left, right, switched)
        for endpoint in range(2):
            baseline = Ranking(y, reading[endpoint], mask[2])
            metrics[:, m, endpoint, 2] = baseline.ap, baseline.auc
        for c, (endpoint, region) in enumerate(CHANNEL_COORDS):
            score = reading[endpoint]
            ranking = Ranking(y, score, mask[region])
            metrics[0, m, endpoint, region] = ranking.ap, ranking.auc
            intermediate[0, m, c] = ranking.ap
            for label, rows in enumerate(partitions):
                for start in range(0, len(rows), BLOCK):
                    subset = rows[start:start + BLOCK]
                    pair = actors[subset]
                    before = score[pair].copy()
                    if region == 2:
                        # W switches original-high U -> L and original-low L -> U.
                        after = np.column_stack((left[pair[:, 0]], right[pair[:, 1]]))
                    else:
                        after = before.copy()
                        before[:, 1 - region] = -np.inf
                        after[:, region] = -np.inf
                    ap, auc, t, mid = exchange(ranking, pair, before, after, bool(label))
                    route = subset + 1
                    metrics[route, m, endpoint, region, 0] = ap
                    metrics[route, m, endpoint, region, 1] = auc
                    terms[route, m, c] = t
                    intermediate[route, m, c] = mid

    metrics[:, :, 2, 0] = metrics[:, :, 1, 0]
    metrics[:, :, 2, 1] = metrics[:, :, 0, 1]
    ap = np.stack([metrics[:, :, e, r, 0] for e, r in CHANNEL_COORDS], axis=-1)
    delta = ap - ap[0]
    order_average = ((intermediate - ap[0, ..., None]) +
                     (ap[..., None] - intermediate[..., ::-1])) / 2
    audit = dict(
        direct=close(terms[..., 2], terms[..., 0] - terms[..., 1], 'direct precision accounting'),
        endpoint=close(terms[..., 2:].sum(axis=-1), delta, 'direct and retained AP closure'),
        signed=close(signed_ap(terms[..., 2:].sum(axis=-1)[..., None])[..., 0],
                     signed_ap(delta[..., None])[..., 0], 'signed AP closure'),
        sequential=close(order_average.sum(axis=-1), delta, 'order-averaged AP closure'),
    )
    negative_rows = ~y[actors[:, 0]]
    require(not terms[1:][negative_rows, ..., :3].any(), 'normal swaps have no direct term')
    return dict(metrics=metrics, ap_terms=terms, intermediate_ap=intermediate,
                order_average=order_average), audit


def comparisons(metrics):
    high = metrics[..., 1, 0, :] - metrics[..., 0, 0, :]
    low = metrics[..., 0, 1, :] - metrics[..., 1, 1, :]
    whole = metrics[..., 2, 2, :]
    whole_l = whole - metrics[..., 0, 2, :]
    whole_u = whole - metrics[..., 1, 2, :]
    margins = np.stack((high, low, whole - whole[0], whole_l, whole_u), axis=-2)
    inputs = np.concatenate((high, low, whole_l[..., :1], whole_u[..., :1]), axis=-1)
    flags = ee.se.flags(inputs)
    precision = ee.se.flags(inputs[..., None, :])
    require(np.array_equal(flags, precision.all(axis=1)), 'both-precision flags')
    return dict(margins=margins, flags=flags, lost=flags[0] & ~flags,
                precision_flags=precision, precision_lost=precision[0] & ~precision)


def choose_directions(arrays):
    prior = arrays['prior']
    observed = np.all(prior[:, [0, 1, 4, 5]], axis=1)
    selection = tuple(int(i) for i in np.flatnonzero(observed))
    groups = ee.groups()
    require(len(selection) == 31 and observed[groups['grid']].sum() == 10
            and observed[groups['scale']].sum() == 21 and not observed[groups['CT4411']].any(),
            'P21f original joint winners')
    return selection


def load_inputs():
    """Open the pinned P21f evidence and exactly the P21d score array it used."""
    root = run_dir(ee.TAG)
    native = root / 'accepted.json'
    pointer = load(ee.ARCHIVE / 'accepted.json')
    seal = load(ee.LOCK)
    receipt = load(native)
    require(hashfile(native) == pointer['sha256'] == P21F_RECEIPT
            and receipt['stamp'] == pointer['stamp'] == seal['stamp'] == P21F_STAMP
            and receipt['run'] == pointer['run'] == root.name
            and digest(seal['spec']) == P21F_STAMP, 'pinned P21f receipt')
    arrays = {}
    for name in GLOBALS[:-2]:
        require(hashfile(root / (name + '.npy')) == receipt['arrays'][name], f'P21f array {name}')
        arrays[name] = ee.ts.open_array(root, name)
    query_path = root / 'queries.json'
    require(hashfile(query_path) == receipt['queries'], 'P21f queries hash')
    queries = load(query_path)['rows']
    require(keyset(queries) == receipt['population'] and np.array_equal(arrays['index'], ee.INDEX)
            and [r['index'] for r in queries] == list(range(1004))
            and np.array_equal(arrays['y'], arrays['truth'] > 0)
            and np.array_equal(arrays['y'], [q['gold'] for q in queries]), 'P21f image order')
    assignment, matching = ee.assignments(arrays['truth'], arrays['gate'], arrays['singleton'],
                                          arrays['bands'], arrays['ap192'])
    require(np.array_equal(arrays['assignment'], assignment) and len(assignment) == 49362
            and np.array_equal(arrays['matching'], matching), 'complete P21f swap coordinates')

    score_root = run_dir(ee.ts.NAME)
    score_receipt_path = score_root / 'accepted.json'
    score_receipt_sha = hashfile(score_receipt_path)
    p21d = load(score_receipt_path)
    require(score_receipt_sha == seal['spec']['parent'][ee.ts.NAME]
            and p21d['population'] == receipt['population']
            and hashfile(score_root / 'scores.npy') == p21d['files']['scores.npy']
            and hashfile(score_root / 'gate.npy') == p21d['files']['gate.npy'],
            'P21f parent scores and gate')
    score_bank = ee.ts.open_array(score_root, 'scores')
    require(np.array_equal(ee.ts.open_array(score_root, 'gate')[ee.ss.RISK], arrays['gate'])
            and np.array_equal(score_bank[:, ee.ts.STATIC.index('AP192')], arrays['ap192']),
            'P21d/P21f fixed gate and reference score')
    directions = choose_directions(arrays)
    arrays['source_route'] = np.arange(len(assignment), dtype=np.int32)
    arrays['directions'] = np.array(directions, dtype=np.int32)
    return Inputs(arrays, queries, directions, root, receipt, score_receipt_sha, score_bank)


def select(inputs, routes, directions):
    """Restrict a real-data smoke run while preserving every P21f coordinate."""
    arrays = dict(inputs.arrays)
    for key in ('assignment', 'matching', 'source_route'):
        arrays[key] = arrays[key][routes]
    arrays['directions'] = np.asarray(directions, dtype=np.int32)
    return Inputs(arrays, inputs.queries, tuple(directions), inputs.native_root,
                  inputs.native_receipt, inputs.p21d_receipt, inputs.score_bank)


def direction(inputs, i):
    data = inputs.arrays
    index = ee.ts.hc.row_index(ee.ARMS[i])
    require(index == data['index'][i], 'P21d arm/score column alignment')
    columns = [ee.ts.s.NAMES[k][index] for k in ('low', 'high')]
    raw = inputs.score_bank[:, columns]
    scores = np.stack((raw, ee.ts.hc.m.rounded(raw)))
    require(tuple(MODES) == ('original', 'rounded'), 'P21f precision order')
    result, audit = calculate(data['y'], data['gate'], scores, data['assignment'])
    result.update(scores=scores, **comparisons(result['metrics']))
    native = ee.read_part(inputs.native_root, inputs.native_receipt, i)
    src = data['source_route']
    metrics = native['metrics'][src]
    audit['native_metrics'] = close(result['metrics'], metrics, 'P21f native AP/AUROC')
    response = ee.contrasts(metrics, native['pairs'][src])
    expected = native['flags'][src]
    require(np.array_equal(result['flags'], expected)
            and np.array_equal(expected, ee.se.flags(response))
            and np.array_equal(result['precision_flags'], ee.se.flags(response[..., None, :]))
            and result['flags'][0, FLAGS.index('joint')], f'P21f native flag replay {ee.ARMS[i]}')
    audit['native_flags'] = True
    audit['native_precision_flags'] = True
    return result, audit


def scope(inputs, smoke):
    return dict(
        schema=1, authorization=AUTH, p21f_stamp=P21F_STAMP, p21f_receipt=P21F_RECEIPT,
        p21d_receipt=inputs.p21d_receipt, population=keyset(inputs.queries),
        routes=len(inputs.arrays['assignment']), images=len(inputs.queries),
        directions=list(inputs.directions), smoke=smoke, tolerance=TOL, block=BLOCK,
        modes=list(MODES), criteria=list(FLAGS), terms=list(TERMS), actors=list(ACTORS),
        matching=list(ee.LEVELS), channels=list(CHANNELS), comparisons=list(COMPARISONS),
        methods=list(ee.ENDPOINTS), regions=['high', 'low', 'whole'], metrics=list(ee.ss.METRICS),
        truth=list(ee.TRUTH), numpy=np.__version__, python=sys.version,
        sources={name: hashfile(HERE / name) for name in (
            'PLAN.md', 'ep_compute.py', 'test_ep.py', '../exact_exchange/ee_compute.py',
            '../stratum_swap/ss_report.py', '../high_side/high_metrics.py',
            '../operations/control.py', '../operations/context.py', '../../runtime.sh')},
    )


def fixed(path, fields, verify=False):
    if R in path.resolve().parents:
        return ee.s.rs.fixed(path, fields, verify)
    require(Path('/tmp') in path.resolve().parents and not verify, 'smoke destination')
    with path.open('xb') as stream:
        stream.write((json.dumps(fields, sort_keys=True, allow_nan=False) + '\n').encode())
    return fields


def stable_array(path, value, verify):
    if R in path.resolve().parents:
        return ee.s.rs.stable_array(path, value, verify)
    require(Path('/tmp') in path.resolve().parents and not verify, 'smoke destination')
    with path.open('xb') as stream:
        np.save(stream, value, allow_pickle=False)
    return hashfile(path)


def part_path(root, i):
    return root / 'pieces' / f'{i:03d}'


def piece_fields(i, stamp):
    groups = ee.groups()
    family = 'grid' if i in groups['grid'] else 'scale'
    return dict(index=i, source_index=int(ee.INDEX[i]), stamp=stamp, arm=ee.ARMS[i], group=family)


def worker(i):
    inputs, root, stamp, verify = CURRENT
    directory = part_path(root, i)
    path = directory / 'accepted.json'
    fields = piece_fields(i, stamp)
    fields['native_piece'] = inputs.native_receipt['pieces'][i]
    if path.exists() and not verify:
        ee.ts.accepted_part(directory, fields, PIECE)
    else:
        require(verify or time.time() < END, 'P21g execution window ended')
        start = time.process_time()
        values, audit = direction(inputs, i)
        directory.mkdir(parents=True, exist_ok=True)
        files = {name + '.npy': stable_array(directory / (name + '.npy'), values[name], verify)
                 for name in PIECE}
        if not path.exists() and not verify:
            fields['cpu_seconds'] = time.process_time() - start
        elif path.exists():
            fields['cpu_seconds'] = load(path)['cpu_seconds']
        fixed(path, dict(**fields, audit=audit, files=files), verify)
    return i, hashfile(path)


def collect(inputs, root, spec, workers, verify):
    stamp = digest(spec)
    fixed(root / 'protocol.json', dict(spec=spec, stamp=stamp), verify)
    hashes = {name: stable_array(root / (name + '.npy'), inputs.arrays[name], verify)
              for name in GLOBALS}
    query_path = root / 'queries.json'
    fixed(query_path, dict(population=spec['population'], rows=inputs.queries), verify)
    global CURRENT
    CURRENT = inputs, root, stamp, verify
    seen = {}
    start = time.monotonic()
    try:
        if workers == 1:
            pieces = map(worker, inputs.directions)
            for i, sha in pieces:
                seen[str(i)] = sha
                print('accepted piece', i, ee.ARMS[i], round(time.monotonic() - start, 2), flush=True)
        else:
            with mp.get_context('fork').Pool(workers) as pool:
                for i, sha in pool.imap_unordered(worker, inputs.directions, chunksize=1):
                    seen[str(i)] = sha
                    print('accepted piece', i, ee.ARMS[i], round(time.monotonic() - start, 2), flush=True)
    finally:
        CURRENT = None
    require(spec == scope(inputs, spec['smoke']) and (verify or time.time() < END),
            'P21g final scope')
    config = root / 'config.json'
    fixed(root / 'accepted.json', dict(stamp=stamp, run=root.name, arrays=hashes,
          config=hashfile(config) if config.exists() else None, queries=hashfile(query_path),
          pieces=seen), verify)
    print('accepted', root, 'directions', len(seen), 'routes', spec['routes'], 'verify', verify, flush=True)


def open_run(path=None):
    """Reopen a signed full run, or a signed smoke run at an explicit path."""
    root = Path(path).resolve() if path is not None else run_dir(TAG)
    receipt = load(root / 'accepted.json')
    mark = load(root / 'protocol.json')
    spec = mark['spec']
    require(receipt['run'] == root.name and receipt['stamp'] == mark['stamp'] == digest(spec)
            and spec['p21f_stamp'] == P21F_STAMP and spec['p21f_receipt'] == P21F_RECEIPT
            and set(receipt['arrays']) == set(GLOBALS)
            and set(receipt['pieces']) == {str(i) for i in spec['directions']},
            'P21g top receipt')
    if not spec['smoke']:
        config = root / 'config.json'
        require(hashfile(config) == receipt['config'] and load(config)['scope'] == dict(stamp=mark['stamp'])
                and len(spec['directions']) == 31 and spec['routes'] == 49362, 'P21g run config')
    arrays = {}
    for name, sha in receipt['arrays'].items():
        require(sha == hashfile(root / (name + '.npy')), f'P21g array {name}')
        arrays[name] = ee.ts.open_array(root, name)
    query_path = root / 'queries.json'
    require(hashfile(query_path) == receipt['queries'], 'P21g query hash')
    queries = load(query_path)['rows']
    require(keyset(queries) == spec['population'] and len(queries) == spec['images']
            and np.array_equal(arrays['directions'], spec['directions'])
            and len(arrays['assignment']) == len(arrays['source_route']) == spec['routes'],
            'P21g run axes')
    return root, receipt, Inputs(arrays, queries, tuple(spec['directions']))


def read_part(root, receipt, i):
    """Read a direction by its P21f index, checking receipt and array hashes."""
    directory = part_path(Path(root), i)
    require(hashfile(directory / 'accepted.json') == receipt['pieces'][str(i)], 'P21g piece hash')
    ee.ts.accepted_part(directory, piece_fields(i, receipt['stamp']), PIECE)
    return {name: ee.ts.open_array(directory, name) for name in PIECE}


def smoke_cases(inputs, count):
    arrays = inputs.arrays
    assignment = arrays['assignment']
    labels = arrays['truth'][assignment[1:, 0]]
    rows = {0}
    for truth in range(len(ee.TRUTH)):
        for j in range(len(ee.LEVELS)):
            matched = np.flatnonzero((labels == truth) & arrays['matching'][1:, j]) + 1
            rows.update(matched[:count])
    for actor in (557, 958):
        hits = np.flatnonzero((assignment[:, 1] == actor) & arrays['matching'][:, -1])
        rows.update(hits[:count])
    dirs = tuple(next(i for i in inputs.directions if i in ee.groups()[family])
                 for family in ('grid', 'scale'))
    return select(inputs, sorted(rows), dirs)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', nargs='?', choices=('test', 'smoke', 'run'), default='run')
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--verify', action='store_true')
    cli.add_argument('--out', type=Path, help='new /tmp output directory for smoke')
    cli.add_argument('--smoke-per-cell', type=int, default=4)
    args = cli.parse_args()
    if args.workers < 1 or args.smoke_per_cell < 1 or (args.verify and args.action != 'run'):
        cli.error('use positive counts and reserve --verify for run')
    if args.out is not None and args.action != 'smoke':
        cli.error('--out applies to smoke')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'source the E006 CPU runtime')
    if args.action == 'test':
        suite = unittest.defaultTestLoader.loadTestsFromName('test_ep')
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        require(result.wasSuccessful() and result.testsRun and not result.skipped, 'P21g tests')
        return
    require(socket.gethostname().split('.')[0] == GUARD['host'], 'P21g CPU host')
    require(args.verify or (time.time() < END and hashfile(AUTHORITY_SOURCE) == AUTH),
            'P21g current execution scope')
    inputs = load_inputs()
    if args.action == 'smoke':
        inputs = smoke_cases(inputs, args.smoke_per_cell)
        spec = scope(inputs, True)
        if args.out is None:
            root = Path(tempfile.mkdtemp(prefix='p21g-smoke-', dir='/tmp'))
        else:
            root = args.out.resolve()
            require(Path('/tmp') in root.parents, 'smoke output must be below /tmp')
            root.mkdir()
        collect(inputs, root, spec, args.workers, False)
        saved, receipt, check = open_run(root)
        require(check.directions == inputs.directions, 'smoke direction reload')
        for i in check.directions:
            read_part(saved, receipt, i)
        return

    spec = scope(inputs, False)
    stamp = digest(spec)
    parents = [inputs.native_root.name, run_dir(ee.ts.NAME).name]
    root = run_dir(TAG) if args.verify else allocate(TAG, parents, stamp=stamp)
    config = load(root / 'config.json')
    require(config['tag'] == TAG and config['scope'] == dict(stamp=stamp)
            and config['parents'] == parents and config['plan'] == PLAN
            and config['run'] == root.name and config['authorization'] == AUTH
            and config['budgets'] == GUARD and config['created'] < END, 'P21g run configuration')
    with (root / 'writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(inputs, root, spec, args.workers, args.verify)


if __name__ == '__main__':
    main()

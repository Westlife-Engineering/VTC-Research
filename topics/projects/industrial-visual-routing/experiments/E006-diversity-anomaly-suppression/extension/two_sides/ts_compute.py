"""P21d CPU analysis of complementary fixed endpoints on both sides of the same gate."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
import fcntl
import multiprocessing as mp
import os
from pathlib import Path
import socket
import sys
import time
import unittest

import numpy as np
import sklearn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / subdir) for subdir in ('high_side', 'rank_match')]
import high_compute as hc
import position as rank
import ts_metrics as m
from authority import AUTH, END, GUARD, allocate
from common6 import PLAN, R, ROOT, cohort, csv_rows, digest, hashfile, keyset, load, put, require, run_dir
from ts_metrics import COMPARISONS, ENDPOINTS, FULL, METRICS, MODES, OUTCOMES, REGIONS, SIDES, STAGES, TOL

s, ov, st = hc.s, hc.ov, hc.st
F, I, P = hc.F, hc.I, hc.P
DS = hc.DS
DATASETS = ('KSDD2', 'VisA', 'MVTec')
GATES = hc.GATES
LEVELS, TRUTH, ASSIGNMENTS = rank.LEVELS, rank.TRUTH, rank.LIMIT
SEED = 42
NAME = 'two-sides-test-' + DS
LOCK = R / 'extension/two_sides/plan.json'
RANK_TAG = rank.NAME + DS
PARENTS = (hc.NAME, RANK_TAG, *(hc.t.cr.draw(d) for d in DATASETS))
FILES = ('PLAN.md', 'API.md', 'ts_compute.py', 'ts_metrics.py', 'test_ts_metrics.py',
         '../high_side/high_compute.py', '../high_side/high_metrics.py',
         '../rank_match/position.py', '../fixed_composition/composition.py',
         '../operations/control.py', '../operations/context.py', '../authority.py', '../../runtime.sh')
STATIC = hc.STATIC
COLUMNS = tuple(STATIC[i] for i in hc.HIGH_COLUMNS)
LOCAL = {key: j for j, key in enumerate(COLUMNS)}
AP192 = LOCAL['AP192']
LOW, HIGH = (np.array([LOCAL[STATIC[j]] for j in s.NAMES[key]]) for key in ('low', 'high'))
FOCUS = tuple(dict.fromkeys((*(k for a in ('CT4055', 'CT4411', 'SC1769') for k in (a, s.reverse(a))
                              if k is not None), *ov.PAIRED)))
ENDPOINT_PIECES = tuple((g, lo, min(lo + 8, len(COLUMNS))) for g in range(len(GATES))
                        for lo in range(0, len(COLUMNS), 8))
DIRECTION_PIECES = hc.PIECES
GLOBAL_ARRAYS = ('y', 'truth', 'singleton', 'gate', 'scores', 'delta', 'ranks', 'bands', 'masks',
                 'changed', 'p21_w_vs', 'p22_wins', 'p22_joint', 'p21_points')
GLOBAL_JSON = ('queries', 'cells')
ENDPOINT_ARRAYS = ('permutations', 'metrics', 'omits_high', 'omits_low')
DIRECTION_ARRAYS = ('metrics', 'preference', 'extrema', 'extrema_query', 'omission_counts',
                    'full', 'stage', 'pair_transitions',
                    'random_observed', 'random_mean', 'random_exceed', 'random_tied',
                    'random_positive', 'random_negative', 'random_both', 'random_both_tail', 'random_all')
EXPECTED = dict(risk=175, spread=11, risk_p22_joint_ap192=41)
CURRENT = None


def spec():
    return dict(schema=1, dataset=DS, authority=AUTH, p21c=hc.check(), p15e=rank.check()['stamp'],
                parents={k: hashfile(run_dir(k) / 'accepted.json') for k in PARENTS},
                stats={d: hashfile(st.OUT / d / 'accepted.json') for d in DATASETS},
                sources={k: hashfile(HERE / k) for k in FILES},
                policy=digest([P[k] for k in F]), static=list(STATIC), columns=list(COLUMNS),
                datasets=list(DATASETS), comparators=list(s.REF), references=list(st.REFERENCES),
                gates=list(GATES), levels=list(LEVELS), truth=list(TRUTH), sides=list(SIDES),
                modes=list(MODES), metrics=list(METRICS), endpoints=list(ENDPOINTS),
                full=list(FULL), comparisons=list(COMPARISONS), regions=list(REGIONS),
                outcomes=list(OUTCOMES), stages=list(STAGES), focus=list(FOCUS), expected=EXPECTED,
                seed=SEED, assignments=ASSIGNMENTS, tolerance=TOL, draw_block=m.DRAW_BLOCK,
                python=sys.version, numpy=np.__version__, sklearn=sklearn.__version__,
                endpoint_parts=[list(v) for v in ENDPOINT_PIECES],
                direction_parts=[list(v) for v in DIRECTION_PIECES])


def check():
    mark = load(LOCK)
    require(digest(spec()) == mark['stamp'] == digest(mark['spec']), 'P21d seal drift')
    return mark


def source_array(receipt, key, axes):
    entry = receipt['arrays'][key]
    path = ROOT / entry['path']
    require(path.name == key and entry['axes'] == list(axes) and hashfile(path) == entry['sha256'],
            f'P21 {receipt["dataset"]} {key} binding')
    value = np.load(path, allow_pickle=False, mmap_mode='r')
    require(list(value.shape) == entry['shape'] and value.dtype.str == entry['dtype'],
            f'P21 {key} layout')
    return value


def signed_comparisons(previous, frozen):
    refs, wins, joint = [], [], []
    positions = np.stack((s.NAMES['low'], s.NAMES['high'], len(STATIC) + np.arange(len(F)),
                          np.repeat(STATIC.index('AP192'), len(F))))
    p21_points = None
    p21_stamp = hc.t.cr.check()
    for dataset in DATASETS:
        folder = st.OUT / dataset
        stamp_path = folder / 'accepted.json'
        rec = load(stamp_path)
        axes = rec['axes']
        require(hashfile(stamp_path) == frozen['stats'][dataset] and rec['dataset'] == dataset
                and rec['stamp'] == p21_stamp
                and tuple(axes['switch']) == F and tuple(axes['column']) == s.columns(dataset)
                and tuple(axes['control']) == s.REF and tuple(axes['metric']) == st.METRICS
                and tuple(axes['reference']) == st.REFERENCES
                and tuple(axes['omission_arm']) == st.OMISSION_ARMS, 'P21 statistic inventory')
        values = source_array(rec, 'full_wins.npy', ('switch', 'omission_arm', 'reference'))
        refs.append(values[:, st.OMISSION_ARMS.index('W')])
        names = sorted(k for k in rec['tables'] if k.startswith('wins_'))
        require(names and all(hashfile(folder / k) == rec['tables'][k]['sha256'] for k in names),
                f'{dataset} comparator evidence')
        rows = [row for k in names for row in csv_rows(folder / k)]
        require(tuple(row['arm'] for row in rows) == F and all(row['dataset'] == dataset for row in rows),
                'P21 comparator direction order')
        mask, common = (np.array([[int(ch) for ch in row[key]] for row in rows], dtype=bool)
                        for key in ('mask', 'p22_joint_mask'))
        require(mask.shape == common.shape == (len(F), len(s.REF)), 'P22 comparator layout')
        wins.append(mask)
        joint.append(common)
        if dataset == DS:
            points = source_array(rec, 'points.npy', ('metric', 'column'))
            p21_points = points[[st.METRICS.index(k) for k in METRICS]][:, positions].transpose(2, 1, 0)
    require(p21_points is not None and np.isfinite(p21_points).all()
            and all(np.array_equal(common, np.all(wins, axis=0)) for common in joint)
            and np.array_equal(previous.p21_w_vs, refs[0])
            and np.array_equal(previous.p21_w_mask, wins[0])
            and np.array_equal(previous.p21_w_joint, joint[0]), 'P21c and three-library P22 binding')
    return dict(p21_w_vs=np.stack(refs, axis=1), p22_wins=np.stack(wins, axis=1),
                p22_joint=joint[0], p21_points=p21_points)


def signed_partitions(previous, frozen):
    """Recheck the exact AP192 ranks and KSDD2 group lock against P15e's signed rows."""
    folder = run_dir(RANK_TAG)
    receipt = load(folder / 'accepted.json')
    config = load(folder / 'config.json')
    require(receipt['scope'] == config['scope'] and receipt['scope']['stamp'] == frozen['p15e']
            and receipt['scope']['dataset'] == DS and config['authorization'] == AUTH
            and receipt['run'] == config['run'] == folder.name
            and receipt['configuration'] == hashfile(folder / 'config.json'), 'P15e row binding')
    path = rank.checked_file(folder, receipt, 'rows.csv')
    old = csv_rows(path)
    population = previous.receipt['population']
    _, source = cohort(DS, 'test')
    require(keyset(source) == population and
            all(a['gold'] == b['gold'] for a, b in zip(source, previous.queries, strict=True))
            and len({q['category'] for q in source}) == 1, 'signed KSDD2 truth order')
    truth = rank.prior.labels(source)
    score = previous.scores[:, STATIC.index('AP192')]
    counts = Counter(q['group_id'] for q in source)
    singleton = np.array([counts[q['group_id']] == 1 for q in source])
    ranks, bands = rank.strata(score, truth)
    require(np.array_equal(truth > 0, previous.y) and len(old) == len(source)
            and all(row['dataset'] == DS and row['category'] == source[i]['category']
                    and int(row['row']) == i and row['keyset'] == population
                    and row['truth'] == TRUTH[truth[i]]
                    and int(row['high']) == previous.gate[0, i]
                    and int(row['singleton']) == singleton[i]
                    and float(row['ap192']) == score[i] and float(row['midrank']) == ranks[i]
                    and all(int(row[f'bin_{level}']) == bands[j, i]
                            for j, level in enumerate(LEVELS)) for i, row in enumerate(old)),
            'P15e/AP192 midrank or group lock mismatch')
    return dict(truth=truth, singleton=singleton, ranks=ranks, bands=bands)


def sources(frozen):
    for tag, sha in frozen['parents'].items():
        require(hashfile(run_dir(tag) / 'accepted.json') == sha, f'signed input changed: {tag}')
    previous = hc.Evidence(run_dir(hc.NAME), frozen['p21c'])
    data = {k: getattr(previous, k) for k in ('y', 'gate', 'scores', 'delta')}
    data.update(signed_partitions(previous, frozen), **signed_comparisons(previous, frozen))
    require(len(data['y']) == 1004 and data['y'].sum() == 110
            and data['gate'].sum(axis=1).tolist() == [141, 628], 'P21c KSDD2 population')
    return previous, data


def assignments(truth, bands, singleton, gate, ap192):
    masks = np.empty((len(gate), len(LEVELS), ASSIGNMENTS, len(truth)), dtype=bool)
    changed = np.empty((len(gate), len(LEVELS), ASSIGNMENTS, len(TRUTH)), dtype=np.int16)
    cells = []
    for g, high in enumerate(gate):
        for j, band in enumerate(bands):
            groups = rank.classes(truth, band, singleton)
            draw = rank.last.shuffle(high, groups, [SEED, g, j])
            rank.validate_masks(draw, high, groups, ASSIGNMENTS)
            require(np.all(draw.sum(axis=1) == high.sum()), 'gate population drift')
            masks[g, j] = draw
            for k in range(len(TRUTH)):
                members = truth == k
                require(np.all(draw[:, members].sum(axis=1) == high[members].sum()),
                        'changed side truth count')
                changed[g, j, :, k] = (draw[:, members] != high[members]).sum(axis=1)
        cells.extend(dict(gate=GATES[g], **row)
                     for row in rank.support(truth, bands, high, singleton, masks[g], ap192))
    return masks, changed, cells


def chunk_prefix(g, lo):
    return f'endpoints/{GATES[g]}/{lo:03d}'


def direction_prefix(lo):
    return f'directions/{lo:05d}'


def open_array(root, key):
    return np.load(root / (key + '.npy'), allow_pickle=False, mmap_mode='r')


def accepted_part(folder, expected, arrays):
    record = load(folder / 'accepted.json')
    require(all(record[k] == v for k, v in expected.items())
            and set(record['files']) == {k + '.npy' for k in arrays}
            and all(hashfile(folder / k) == v for k, v in record['files'].items()),
            f'P21d receipt drift {folder}')
    return record


def save_part(folder, fields, array, verify, cpu_start):
    files = {k + '.npy': s.rs.stable_array(folder / (k + '.npy'), v, verify) for k, v in array.items()}
    core = dict(**fields, files=files)
    receipt = folder / 'accepted.json'
    if not receipt.exists() and not verify:
        put(receipt, dict(**core, cpu=time.process_time() - cpu_start, sealed=time.time()))
    require(all(load(receipt)[k] == v for k, v in core.items()), f'P21d part drift {folder}')


def endpoint_fields(stamp, g, lo, hi):
    return dict(stamp=stamp, gate=GATES[g], start=lo, stop=hi, endpoints=list(COLUMNS[lo:hi]))


def direction_fields(stamp, lo, hi):
    return dict(stamp=stamp, start=lo, stop=hi, arms=list(F[lo:hi]))


def endpoint_part(task):
    folder, stamp, verify, y, gates, scores, masks = CURRENT
    g, lo, hi = task
    dst = folder / chunk_prefix(g, lo)
    fields = endpoint_fields(stamp, g, lo, hi)
    if (dst / 'accepted.json').exists() and not verify:
        accepted_part(dst, fields, ENDPOINT_ARRAYS)
        return
    if not verify:
        require(time.time() < END, 'P21d execution target elapsed')
    cpu = time.process_time()
    size = hi - lo
    metrics = np.empty((size, len(SIDES), len(MODES), len(METRICS)))
    omits = [np.empty((size, len(MODES), count, len(METRICS)))
             for count in (int(gates[g].sum()), int((~gates[g]).sum()))]
    permutations = np.empty((size, len(LEVELS), ASSIGNMENTS, len(SIDES), len(MODES), len(METRICS)))
    high = gates[g]
    for j, col in enumerate(range(lo, hi)):
        score = scores[:, col]
        for mode, x in enumerate((score, hc.m.rounded(score))):
            for side, take in enumerate((high, ~high)):
                metrics[j, side, mode], omits[side][j, mode], _ = hc.m.endpoint(y[take], x[take])
            for level, draw in enumerate(masks[g]):
                permutations[j, level, :, :, mode] = m.assignment_metrics(y, x, draw)
    require(np.allclose(permutations[:, :, 0], metrics[:, None], atol=TOL, rtol=0),
            'observed endpoint differs from assignment zero')
    arrays = dict(permutations=permutations, metrics=metrics,
                  **{f'omits_{k}': v for k, v in zip(SIDES, omits, strict=True)})
    save_part(dst, fields, arrays, verify, cpu)


class EndpointBank:
    def __init__(self, folder, stamp, gate):
        self.banks = {}
        self.starts = np.empty(len(COLUMNS), dtype=np.intp)
        for g, lo, hi in ENDPOINT_PIECES:
            dst = folder / chunk_prefix(g, lo)
            accepted_part(dst, endpoint_fields(stamp, g, lo, hi), ENDPOINT_ARRAYS)
            arrays = {key: open_array(dst, key) for key in ENDPOINT_ARRAYS}
            shape = dict(permutations=(len(LEVELS), ASSIGNMENTS, len(SIDES), len(MODES), len(METRICS)),
                         metrics=(len(SIDES), len(MODES), len(METRICS)))
            for side, keep in zip(SIDES, (gate[g], ~gate[g]), strict=True):
                shape['omits_' + side] = (len(MODES), int(keep.sum()), len(METRICS))
            require(all(a.shape == (hi-lo, *shape[k]) and a.dtype == np.float64
                        for k, a in arrays.items()), 'endpoint array layout')
            self.banks[g, lo] = arrays
            self.starts[lo:hi] = lo

    def get(self, gate, col, key):
        lo = self.starts[col]
        return self.banks[gate, lo][key][col-lo]


def audit_endpoints(previous, data, score, endpoints):
    from sklearn.metrics import average_precision_score, roc_auc_score

    error, cases = 0., 0
    columns = sorted({AP192, 0, len(COLUMNS)-1, *(LOW[I[k]] for k in FOCUS[:6]),
                      *(HIGH[I[k]] for k in FOCUS[:6])})
    for g, high in enumerate(data['gate']):
        for col in range(len(COLUMNS)):
            old = previous.omits[g][hc.HIGH_COLUMNS[col]]
            require(np.array_equal(old, endpoints.get(g, col, 'omits_high')),
                    f'P21c original high omission drift {GATES[g]} {COLUMNS[col]}')
        for col in columns:
            values = endpoints.get(g, col, 'metrics')
            permutations = endpoints.get(g, col, 'permutations')
            x = score[:, col]
            for mode, x in enumerate((x, hc.m.rounded(x))):
                for side, take in enumerate((high, ~high)):
                    idx = np.flatnonzero(take)
                    y = data['y'][idx]
                    observed = endpoints.get(g, col, 'omits_' + SIDES[side])[mode]
                    trials = np.unique(np.concatenate([np.flatnonzero(y == k)[[0, -1]] for k in (0, 1)]))
                    for omitted in (None, *trials):
                        keep = np.arange(len(idx)) != omitted if omitted is not None else slice(None)
                        got = values[side, mode] if omitted is None else observed[omitted]
                        expected = np.array([average_precision_score(y[keep], x[idx][keep]),
                                             roc_auc_score(y[keep], x[idx][keep])])
                        error = max(error, float(np.abs(got - expected).max()))
                        cases += 1
                    for j in range(len(LEVELS)):
                        for draw in (1, ASSIGNMENTS // 2, ASSIGNMENTS-1):
                            mask = data['masks'][g, j, draw]
                            subset = mask if side == 0 else ~mask
                            labels, answers = data['y'][subset], x[subset]
                            expected = np.array([average_precision_score(labels, answers),
                                                 roc_auc_score(labels, answers)])
                            got = permutations[j, draw, side, mode]
                            error = max(error, float(np.abs(got - expected).max()))
                            cases += 1
    require(error <= TOL, 'sklearn AP/AUROC audit')
    return dict(sklearn_cases=cases, sklearn_max_abs=error)


def observed_direction(y, x, static_full, pair_signs, regions, gate, lo, hi, endpoints):
    high = gate['high']
    g = gate['index']
    left, right = (endpoints.get(g, col, 'metrics') for col in (lo, hi))
    metrics = np.stack((left, right), axis=2)
    point = m.preference(left, right)
    omission = []
    for side, key in enumerate(SIDES):
        idx = gate['images'][side]
        a, b = (endpoints.get(g, col, 'omits_' + key) for col in (lo, hi))
        removed = (b-a) if side == 0 else (a-b)
        omission.append(m.omission_summary(removed, idx, y[idx]))
    extremum, location, count = [np.stack(z) for z in zip(*omission, strict=True)]
    full = static_full[[lo, hi, AP192, AP192]].transpose(1, 0, 2).copy()
    pairs = []
    for mode, score in enumerate(x):
        left, right = score[:, lo], score[:, hi]
        full[mode, 2] = m.score_metrics(y, np.where(high, right, left))
        pairs.append(m.pair_contributions(y, np.column_stack((left, right)),
                                          pair_signs[mode, [lo, hi]], regions))
    return dict(metrics=metrics, preference=point, extrema=extremum, extrema_query=location,
                omission_counts=count, full=full, stage=m.stage_flags(point, extremum, full),
                pair_transitions=np.stack(pairs))


def direction_part(task):
    folder, stamp, verify, y, x, static_full, pair_signs, gates, regions, endpoints = CURRENT
    lo, hi = task
    dst = folder / direction_prefix(lo)
    fields = direction_fields(stamp, lo, hi)
    if (dst / 'accepted.json').exists() and not verify:
        accepted_part(dst, fields, DIRECTION_ARRAYS)
        return
    if not verify:
        require(time.time() < END, 'P21d execution target elapsed')
    cpu = time.process_time()
    rows = []
    for i in range(lo, hi):
        g = s.GATE[i]
        left, right = LOW[i], HIGH[i]
        observed = observed_direction(y, x, static_full, pair_signs, regions[g],
                                      gates[g], left, right, endpoints)
        a, b = (endpoints.get(g, col, 'permutations') for col in (left, right))
        rows.append(dict(**observed, **m.summarize(m.preference(a, b))))
    arrays = {key: np.stack([row[key] for row in rows]) for key in DIRECTION_ARRAYS}
    save_part(dst, fields, arrays, verify, cpu)


def parallel_parts(function, tasks, payload, workers):
    global CURRENT
    CURRENT = payload
    try:
        if workers == 1:
            for task in tasks:
                function(task)
        else:
            with mp.get_context('fork').Pool(workers) as pool:
                for i, _ in enumerate(pool.imap(function, tasks), start=1):
                    if i == 1 or i % 10 == 0 or i == len(tasks):
                        print(f'P21d {function.__name__}', i, len(tasks), flush=True)
    finally:
        CURRENT = None


def directions(folder, stamp):
    rows = {key: [] for key in DIRECTION_ARRAYS}
    for lo, hi in DIRECTION_PIECES:
        part = folder / direction_prefix(lo)
        accepted_part(part, direction_fields(stamp, lo, hi), DIRECTION_ARRAYS)
        for key in rows:
            values = open_array(part, key)
            require(values.shape[0] == hi-lo, 'P21d direction shard size')
            rows[key].append(values)
    return {key: np.concatenate(values) for key, values in rows.items()}


def audit_directions(previous, data, by_arm):
    point = by_arm['metrics']
    full = by_arm['full']
    pref = by_arm['preference']
    trans = by_arm['pair_transitions']
    extrema = by_arm['extrema']
    count = by_arm['omission_counts']
    require(np.array_equal(point[:, 0], previous.metrics)
            and np.array_equal(extrema[:, 0], previous.extrema)
            and np.array_equal(count[:, 0], previous.omission_counts)
            and np.array_equal(by_arm['extrema_query'][:, 0], previous.extrema_query)
            and np.array_equal(trans[:, :, 0, 0], previous.transitions), 'P21c high directions mismatch')
    full_error = float(np.max(np.abs(full[:, 0] - data['p21_points'])))
    head_error = float(np.max(np.abs(full[:, :, [0, 2, 3], 0] -
                                     previous.heads[..., hc.HEADS.index('raw')].swapaxes(1, 2))))
    draw_error = float(np.max(np.abs(by_arm['random_observed'] - pref[:, None])))
    require(max(full_error, head_error, draw_error) <= TOL, 'P21, P21c, or assignment-zero disagreement')

    total = np.stack([trans[:, :, :, r].sum(axis=(-2, -1)) for r in range(len(REGIONS))], axis=-1)
    label = data['y'] == 1
    expected = np.array([[a.sum() * b.sum() for a, b in (
        (gate & label, gate & ~label), (~gate & label, ~gate & ~label),
        (gate & label, ~gate & ~label), (~gate & label, gate & ~label))] for gate in data['gate']])[s.GATE]
    require(np.all(total == expected[:, None, None, :]), 'pair-region denominators')
    paired = trans.sum(axis=3)
    weights = np.arange(3)
    value = np.stack((paired.sum(axis=-1) @ weights, paired.sum(axis=-2) @ weights), axis=-1)
    auc = np.stack((full[:, :, [0, 1], 1], full[:, :, [0, 2], 1], full[:, :, [1, 2], 1]), axis=2)
    require(np.array_equal(value / (2 * label.sum() * (~label).sum()), auc), 'full pair AUROC closure')

    a, b = ov.pairs()
    require(np.array_equal(pref[a], -pref[b])
            and np.array_equal(extrema[a], -extrema[b, ..., ::-1])
            and np.array_equal(count[a], count[b, ..., ::-1])
            and np.array_equal(by_arm['extrema_query'][a], by_arm['extrema_query'][b, ..., ::-1])
            and np.array_equal(trans[a, :, 0], trans[b, :, 0].swapaxes(-1, -2))
            and np.array_equal(by_arm['random_mean'][a], -by_arm['random_mean'][b])
            and np.array_equal(by_arm['random_positive'][a], by_arm['random_negative'][b])
            and np.array_equal(by_arm['random_tied'][a], by_arm['random_tied'][b])
            and np.all(by_arm['random_exceed'][a] + by_arm['random_exceed'][b] +
                       by_arm['random_tied'][a] == ASSIGNMENTS-1), 'reverse preference accounting')
    passed = by_arm['stage'][:, STAGES.index('pass')]
    risk, spread = (passed & (s.GATE == j) for j in range(len(GATES)))
    joint = data['p22_joint'][:, s.REF.index('AP192')]
    actual = dict(risk=int(risk.sum()), spread=int(spread.sum()),
                  risk_p22_joint_ap192=int((risk & joint).sum()))
    differences = {k: actual[k]-v for k, v in EXPECTED.items()}
    flags = full[:, :, 2, 0] - full[:, :, 3, 0] > TOL
    detail = {name: dict(passed=int(mask.sum()), signed_KSDD2_ap192=int(
        (mask & (data['p21_w_vs'][:, 0, st.REFERENCES.index('AP192')] == 1)).sum()),
        KSDD2_ap192_original_tol=int((mask & flags[:, 0]).sum()),
        KSDD2_ap192_both_tol=int((mask & flags.all(axis=1)).sum()),
        p22_joint_ap192=int((mask & joint).sum())) for name, mask in zip(GATES, (risk, spread), strict=True)}
    return dict(p21_point_max_abs=full_error, p21c_head_max_abs=head_error, sample0_max_abs=draw_error,
                reverse_pairs=len(a), expected=EXPECTED, actual=actual, count_difference=differences,
                threshold_counts=detail, anchor={k: dict(preference=pref[I[k]].tolist(),
                    passed=bool(passed[I[k]])) for k in FOCUS[:6]})


def config_for(folder, mark, payload):
    path = folder / 'config.json'
    cfg = load(path)
    require(cfg['tag'] == NAME and cfg['run'] == folder.name and cfg['plan'] == PLAN
            and cfg['scope'] == payload and cfg['authorization'] == AUTH and cfg['budgets'] == GUARD
            and cfg['parents'] == [run_dir(k).name for k in PARENTS]
            and mark['sealed'] <= cfg['created'] < END, 'P21d registration binding')
    return hashfile(path)


def scope(mark, population):
    return dict(stamp=mark['stamp'], population=population, dataset=DS, policies=len(F),
                masks=ASSIGNMENTS, input_receipts=mark['spec']['parents'])


def part_receipts():
    return [*(f'{chunk_prefix(g, lo)}/accepted.json' for g, lo, _ in ENDPOINT_PIECES),
            *(f'{direction_prefix(lo)}/accepted.json' for lo, _ in DIRECTION_PIECES)]


def producer(mark, workers, verify):
    start = time.monotonic()
    stamp = mark['stamp']
    previous, data = sources(mark['spec'])
    population = previous.receipt['population']
    payload = scope(mark, population)
    folder = run_dir(NAME) if verify else allocate(NAME, [run_dir(k).name for k in PARENTS], **payload)
    config = config_for(folder, mark, payload)
    y, gate = data['y'], data['gate']
    xs = np.ascontiguousarray(data['scores'][:, hc.HIGH_COLUMNS])
    data['masks'], data['changed'], cells = assignments(data['truth'], data['bands'],
                                                       data['singleton'], gate, xs[:, AP192])
    require(set(data) == set(GLOBAL_ARRAYS), 'P21d observed array inventory')
    files = {k+'.npy': s.rs.stable_array(folder / (k+'.npy'), v, verify) for k, v in data.items()}
    for name, values in (('queries', previous.queries), ('cells', cells)):
        path = folder / (name+'.json')
        s.rs.fixed(path, dict(population=population, rows=values), verify)
        files[path.name] = hashfile(path)

    parallel_parts(endpoint_part, ENDPOINT_PIECES, (folder, stamp, verify, y, gate, xs, data['masks']),
                   workers)
    bank = EndpointBank(folder, stamp, gate)
    diagnostic = audit_endpoints(previous, data, xs, bank)
    print('P21d endpoint audit', diagnostic, flush=True)
    x = np.stack((xs, hc.m.rounded(xs)))
    static = np.array([[m.score_metrics(y, z) for z in v.T] for v in x]).transpose(1, 0, 2)
    signs = np.array([[m.signs(y, z) for z in v.T] for v in x])
    regions = [m.pair_regions(y, high) for high in gate]
    gates = [dict(index=g, high=high, images=(np.flatnonzero(high), np.flatnonzero(~high)))
             for g, high in enumerate(gate)]
    parallel_parts(direction_part, DIRECTION_PIECES,
                   (folder, stamp, verify, y, x, static, signs, gates, regions, bank), workers)
    result = directions(folder, stamp)
    diagnostic.update(audit_directions(previous, data, result))
    receipts = part_receipts()
    files.update({k: hashfile(folder / k) for k in receipts})
    cpu = sum(load(folder / k)['cpu'] for k in receipts)
    require(check() == mark, 'P21d input drift')
    if not verify:
        require(time.time() < END, 'P21d execution target elapsed')
    accept = dict(**payload, files=files, diagnostics=diagnostic,
                  run=folder.name, config=config, worker_cpu=cpu)
    s.rs.fixed(folder / 'accepted.json', accept, verify)
    print('P21d accepted', folder, 'verify', verify, 'seconds', round(time.monotonic()-start, 1),
          diagnostic, flush=True)


class Evidence:
    """Read immutable P21d arrays and resolve a shared draw to its original images."""

    def __init__(self, folder, mark):
        self.folder = folder
        self.receipt = load(folder / 'accepted.json')
        rec = self.receipt
        payload = scope(mark, rec['population'])
        expected = {*(k+'.npy' for k in GLOBAL_ARRAYS), *(k+'.json' for k in GLOBAL_JSON), *part_receipts()}
        require(rec['config'] == config_for(folder, mark, payload) and rec['run'] == folder.name
                and all(rec[k] == v for k, v in payload.items()) and set(rec['files']) == expected
                and all(hashfile(folder / k) == sha for k, sha in rec['files'].items()), 'P21d top receipt')
        for key in GLOBAL_ARRAYS:
            setattr(self, key, open_array(folder, key))
        for key in GLOBAL_JSON:
            value = load(folder / (key+'.json'))
            require(value['population'] == rec['population'], 'P21d image keyset binding')
            setattr(self, key, value['rows'])
        require(keyset(self.queries) == rec['population']
                and [row['index'] for row in self.queries] == list(range(len(self.y)))
                and np.array_equal(self.y, [row['gold'] for row in self.queries])
                and np.array_equal(self.y, self.truth > 0)
                and np.all(self.masks[:, :, 0] == self.gate[:, None]), 'P21d original order')
        self.bank = EndpointBank(folder, mark['stamp'], self.gate)
        for key, v in directions(folder, mark['stamp']).items():
            setattr(self, key, v)
        self.arms, self.reverse = F, ov.REV
        self.families, self.focus = ov.groups(), FOCUS
        self.gate_index = s.GATE
        self.low_columns, self.high_columns = LOW, HIGH

    def endpoint(self, gate, column):
        """Absolute metrics for one static endpoint, with assignment zero observed."""
        g = GATES.index(gate) if isinstance(gate, str) else gate
        col = LOCAL[column] if isinstance(column, str) else column
        require(g in range(len(GATES)) and col in range(len(COLUMNS)), 'P21d endpoint locator')
        return self.bank.get(g, col, 'permutations')

    def deletions(self, arm, side):
        i = hc.row_index(arm)
        g = self.gate_index[i]
        high = self.gate[g]
        j = SIDES.index(side)
        scores = (self.bank.get(g, col, 'omits_' + side)
                  for col in (self.low_columns[i], self.high_columns[i]))
        return np.flatnonzero((high, ~high)[j]), np.stack(tuple(scores), axis=1)

    def raw_scores(self, arm, mode='original'):
        i = hc.row_index(arm)
        g = self.gate_index[i]
        left, right = (self.scores[:, s.NAMES[key][i]] for key in ('low', 'high'))
        answers = np.column_stack((left, right, np.where(self.gate[g], right, left),
                                   self.scores[:, STATIC.index('AP192')]))
        require(mode in MODES, 'P21d score mode')
        return hc.m.rounded(answers) if mode == 'rounded' else answers

    def shuffled(self, arm):
        i = hc.row_index(arm)
        g = self.gate_index[i]
        return m.preference(self.endpoint(g, self.low_columns[i]), self.endpoint(g, self.high_columns[i]))

    def direction(self, arm):
        i = hc.row_index(arm)
        return dict(**P[F[i]], index=i, reverse=None if self.reverse[i] < 0 else F[self.reverse[i]],
                    delta=self.delta[i], p21_w_vs=self.p21_w_vs[i],
                    p22_wins=self.p22_wins[i], p22_joint=self.p22_joint[i], **{
                        key: getattr(self, key)[i] for key in DIRECTION_ARRAYS})


def open_results():
    s.install()
    return Evidence(run_dir(NAME), check())


def tests():
    suite = unittest.defaultTestLoader.loadTestsFromName('test_ts_metrics')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.testsRun >= 7 and result.wasSuccessful() and not result.skipped, 'P21d synthetic tests')


def run(mode, workers, verify):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and workers >= 1
            and (not verify or mode == 'run'), 'P21d CPU invocation')
    if mode == 'test':
        tests()
        return
    s.install()
    marker = R / 'control' / (NAME + '-id')
    if mode == 'check':
        mark = check()
        if marker.exists() and (run_dir(NAME) / 'accepted.json').exists():
            Evidence(run_dir(NAME), mark)
        print('P21d checked', mark['stamp'], flush=True)
        return

    require(socket.gethostname().split('.')[0] == GUARD['host'], 'P21d GPU41 CPU only')
    tests()
    if not verify:
        require(time.time() < END, 'P21d execution target elapsed')
        LOCK.parent.mkdir(parents=True, exist_ok=True)
    process_lock = nullcontext() if verify else LOCK.with_name('writer.lock').open('a')
    with process_lock as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == 'seal':
            require(not LOCK.exists() and not marker.exists(), 'P21d already sealed or registered')
            frozen = spec()
            require(spec() == frozen, 'P21d input drift during seal')
            put(LOCK, dict(spec=frozen, stamp=digest(frozen), sealed=time.time()), pretty=True)
            print('P21d sealed', check()['stamp'], flush=True)
        else:
            producer(check(), workers, verify)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('test', 'seal', 'check', 'run'))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.mode, args.workers, args.verify)

"""P21c CPU evidence from the signed P21/P21b KSDD2 answers."""
from argparse import ArgumentParser
from contextlib import nullcontext
import fcntl
from pathlib import Path
import multiprocessing as mp
import os
import sys
import time
import unittest

import numpy as np

import high_metrics as m
from high_metrics import GROUPS, HEADS, METRICS, MODES, ORIGINS, OUTCOMES

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'tie_resolution'), str(HERE.parent)]
import tie_report as tr
import tie_run as t
from authority import AUTH, allocate
from common6 import R, ROOT, csv_rows, digest, hashfile, keyset, load, put, require, run_dir

s, ov, st = t.s, t.ov, t.st
DS, F, I, P = t.DS, t.F, t.I, t.P
GATES = s.a.GATES
NAME = 'high-side-test-' + DS
LOCK = R / 'extension/high_side/plan.json'
PARENTS = (t.NAME, *t.PARENT)
STATIC = s.STATIC
HIGH_COLUMNS = tuple(sorted({STATIC.index('AP192'), *map(int, s.NAMES['low']), *map(int, s.NAMES['high'])}))
ENDPOINTS = ('L', 'W')
QUERY_FIELDS = ('source', 'split', 'id', 'category', 'group_id', 'sha256', 'pixel_sha', 'revision')
FILES = ('PLAN.md', 'high_compute.py', 'high_metrics.py', 'test_high_metrics.py',
         '../authority.py', '../tie_resolution/tie_report.py')
PIECES = t.PIECES
PART_ARRAYS = ('heads', 'offsets', 'groups', 'transitions')
GLOBAL_ARRAYS = ('y', 'gate', 'delta', 'scores', 'metrics', 'extrema', 'extrema_query',
                 'omission_counts', 'p21_w_vs', 'p21_w_mask', 'p21_w_joint')
CURRENT = None
TOL = m.AP_TOL


def spec():
    return dict(schema=1, dataset=DS, authority=AUTH, p21b=t.check(),
                parents={tag: hashfile(run_dir(tag) / 'accepted.json') for tag in PARENTS},
                p21_stats=hashfile(st.OUT / DS / 'accepted.json'),
                sources={name: hashfile(HERE / name) for name in FILES},
                policy=digest([P[k] for k in F]), static=list(STATIC), high_columns=list(HIGH_COLUMNS),
                gates=list(GATES), origins=list(ORIGINS), modes=list(MODES),
                endpoints=list(ENDPOINTS), metrics=list(METRICS), outcomes=list(OUTCOMES),
                heads=list(HEADS), groups=list(GROUPS), images=1004, positives=110,
                parts=[list(v) for v in PIECES], p21_comparators=list(s.REF),
                p21_references=list(st.REFERENCES))


def check():
    record = load(LOCK)
    require(digest(spec()) == record['stamp'] == digest(record['spec']), 'P21c seal mismatch')
    return record['stamp']


def parent_wins():
    """Keep the signed P21 W comparisons, including its P22 joint outcomes."""
    folder = st.OUT / DS
    receipt = load(folder / 'accepted.json')
    meta = receipt['arrays']['full_wins.npy']
    path = ROOT / meta['path']
    require(hashfile(path) == meta['sha256']
            and tuple(receipt['axes']['switch']) == F
            and tuple(receipt['axes']['reference']) == st.REFERENCES
            and tuple(receipt['axes']['omission_arm']) == st.OMISSION_ARMS,
            'P21 W comparison binding')
    comparisons = np.load(path, allow_pickle=False)[:, st.OMISSION_ARMS.index('W')]
    names = sorted(k for k in receipt['tables'] if k.startswith('wins_'))
    require(names and all(hashfile(folder / k) == receipt['tables'][k]['sha256'] for k in names),
            'P21 W comparator mask binding')
    rows = [row for k in names for row in csv_rows(folder / k)]
    require(tuple(row['arm'] for row in rows) == F, 'P21 W comparator mask order')
    mask, joint = (np.array([[int(ch) for ch in row[key]] for row in rows], dtype=np.uint8)
                   for key in ('mask', 'p22_joint_mask'))
    require(mask.shape == joint.shape == (len(F), len(s.REF)) and (joint <= mask).all(),
            'P21 W gate outcomes')
    return dict(p21_w_vs=comparisons, p21_w_mask=mask, p21_w_joint=joint)


def inputs():
    parent, delta, y, matched_gate = tr.inputs()
    received = load(parent / 'accepted.json')
    expected = {'y.npy', 'delta.npy', 't.npy', *(f'batches/{lo:05d}/accepted.json' for lo, _ in PIECES)}
    require(received['run'] == parent.name and received['policies'] == len(F)
            and received['pieces'] == len(PIECES) and set(received['files']) == expected,
            'P21b complete receipt inventory')
    q, z = t.inputs()
    prior = load(s.LOCK)['design']['prior']
    q_again, scores, w, states, _ = s.hosts('test', DS, prior)
    gate = states.T.astype(bool)
    require(q_again == q and scores.shape == (1004, len(STATIC)) and np.isfinite(scores).all()
            and gate.shape == (2, 1004) and tuple(GATES) == ('risk', 'spread')
            and gate[0].sum() == 141 and np.isin(states, (0, 1)).all(), 'P21c source population')
    require(keyset(q) == received['population'] and np.array_equal(z['y'], y)
            and np.array_equal(z['delta'], delta)
            and np.array_equal(z['t'], matched_gate)
            and np.array_equal(gate[s.GATE], matched_gate)
            and np.array_equal(scores[:, s.NAMES['low']].T, z['x'])
            and np.array_equal(scores[:, STATIC.index('AP192')], z['a'])
            and np.array_equal(w.T, z['w']), 'P21/P21b original source mismatch')
    language = scores[:, HIGH_COLUMNS]
    require(np.max(np.abs(language - m.rounded(language))) <= 5.e-7,
            'switch endpoint or AP192 answers outside 1/8 bands')
    queries = [dict(index=i, gold=int(row['gold']), **{k: row[k] for k in QUERY_FIELDS})
               for i, row in enumerate(q)]
    return z, dict(y=y, gate=gate, delta=delta, scores=scores, **parent_wins()), queries, parent, keyset(q)


def signed_groups(y, gate, score, shift, old_head, old_block, old_pair):
    """Rebuild all P21b original score groups and both priority orders before rounding."""
    head, original = m.tie_groups(y, gate, score)
    rounded_head, rounded = m.tie_groups(y, gate, m.rounded(score))
    require(original.shape[0] == old_block.shape[0]
            and np.array_equal(original[:, :5], old_block[:, :5]), 'P21b original group counts')
    moved = score + gate * shift
    recomputed = np.r_[head[:3], m.average_precision(y, moved), rounded_head[0],
                       m.average_precision(y, m.rounded(moved))]
    score_error = max(float(np.max(np.abs(original[:, 5:8] - old_block[:, 5:8]))),
                      float(np.max(np.abs(recomputed - old_head[:6]))),
                      float(np.max(np.abs(recomputed[[0, 3]] - old_pair))))
    require(score_error < TOL, 'P21b AP and group contributions')
    return np.stack((head, rounded_head)), (original, rounded), score_error


def sampled_endpoint_checks(data, values, deletions):
    from sklearn.metrics import average_precision_score, roc_auc_score

    errors = []
    focus = {s.NAMES[end][I[k]] for k in ov.PAIRED for end in ('low', 'high')}
    focus.update({HIGH_COLUMNS[0], STATIC.index('AP192'), HIGH_COLUMNS[-1]})
    for g, gate in enumerate(data['gate']):
        labels = data['y'][gate]
        trials = [None]
        for label in (0, 1):
            matches = np.flatnonzero(labels == label)
            trials.extend((matches[0], matches[len(matches)//2], matches[-1]))
        for col in sorted(focus):
            scores = data['scores'][gate, col]
            for mode, score in enumerate((scores, m.rounded(scores))):
                for index in trials:
                    keep = np.ones(len(labels), dtype=bool)
                    if index is not None:
                        keep[index] = False
                    reference = np.array([average_precision_score(labels[keep], score[keep]),
                                          roc_auc_score(labels[keep], score[keep])])
                    observed = values[g, col, mode] if index is None else deletions[g][col, mode, index]
                    errors.append(float(np.abs(observed - reference).max()))
    require(max(errors) < TOL, 'sklearn endpoint and omission audit')
    return dict(sklearn_cases=len(errors), sklearn_max_abs=max(errors))


def high_endpoints(data):
    """Cache each gate/endpoint once; map both directions to the same image order."""
    values = np.full((len(GATES), len(STATIC), len(MODES), len(METRICS)), np.nan)
    deletions, signs = [], []
    for g, gate in enumerate(data['gate']):
        labels = data['y'][gate]
        normal, positive = (labels == 0).sum(), (labels == 1).sum()
        removed = np.full((len(STATIC), len(MODES), len(labels), len(METRICS)), np.nan)
        pairs = np.zeros((len(STATIC), len(MODES), positive, normal), dtype=np.int8)
        for col in HIGH_COLUMNS:
            scores = data['scores'][gate, col]
            for mode, x in enumerate((scores, m.rounded(scores))):
                values[g, col, mode], removed[col, mode], pairs[col, mode] = m.endpoint(labels, x)
        deletions.append(removed)
        signs.append(pairs)
    report = sampled_endpoint_checks(data, values, deletions)
    return values, deletions, signs, report


def static_directions(data, values, deletions):
    low, high = s.NAMES['low'], s.NAMES['high']
    metrics = np.stack((values[s.GATE, low], values[s.GATE, high]), axis=2)
    shape = (len(F), len(MODES), len(METRICS), 2)
    extrema = np.empty(shape)
    location = np.empty(shape, dtype=np.int64)
    counts = np.empty((len(F), len(MODES), len(METRICS), 2, len(OUTCOMES)), dtype=np.int64)
    for g, gate in enumerate(data['gate']):
        directions = np.flatnonzero(s.GATE == g)
        query = np.flatnonzero(gate)
        for i in directions:
            difference = deletions[g][high[i]] - deletions[g][low[i]]
            extrema[i] = np.stack((difference.min(axis=1), difference.max(axis=1)), axis=-1)
            indices = np.stack((difference.argmin(axis=1), difference.argmax(axis=1)), axis=-1)
            location[i] = query[indices]
            for label in (0, 1):
                outcome = difference[:, data['y'][gate] == label, :]
                counts[i, :, :, label, :] = np.stack(
                    ((outcome < -TOL).sum(axis=1), (np.abs(outcome) <= TOL).sum(axis=1),
                     (outcome > TOL).sum(axis=1)), axis=-1)
    a, b = ov.pairs()
    require(np.array_equal(s.GATE[a], s.GATE[b]) and np.array_equal(low[a], high[b])
            and np.array_equal(high[a], low[b])
            and np.array_equal(data['delta'][a], -data['delta'][b])
            and np.array_equal(metrics[a], metrics[b, :, ::-1])
            and np.array_equal(extrema[a], -extrema[b, :, :, ::-1])
            and np.array_equal(location[a], location[b, :, :, ::-1])
            and np.array_equal(counts[a], counts[b, :, :, :, ::-1]), 'reverse orientation')
    return dict(metrics=metrics, extrema=extrema, extrema_query=location, omission_counts=counts)


def piece_arrays(bounds, old_head, old_groups, old_key, z, signs, values):
    start, stop = bounds
    require(old_head.shape == (stop-start, len(ORIGINS), len(t.e.HEAD))
            and len(old_key) == (stop-start)*len(ORIGINS) + 1
            and old_key[0] == 0 and old_key[-1] == len(old_groups)
            and np.all(np.diff(old_key) > 0), 'P21b block layout')
    heads, rows, transitions, errors = [], [], [], []
    for index in range(start, stop):
        g = s.GATE[index]
        lo, hi = (s.NAMES[k][index] for k in ('low', 'high'))
        pair = np.stack([m.transition(left, right)
                         for left, right in zip(signs[g][lo], signs[g][hi], strict=True)])
        got = np.stack([m.margin_auc(table) for table in pair])
        auc = values[g][[lo, hi], :, METRICS.index('auroc')].T
        require(np.array_equal(got, auc),
                'transition marginals')
        transitions.append(pair)
        arm = []
        offset = index - start
        delta = z['delta'][index]
        for origin, (score, shift) in enumerate(((z['x'][index], delta), (z['w'][index], -delta),
                                                (z['a'], delta))):
            k = offset * len(ORIGINS) + origin
            try:
                h0, g0, err = signed_groups(z['y'], z['t'][index], score, shift, old_head[offset, origin],
                                           old_groups[old_key[k]:old_key[k+1]],
                                           z['expected'][index, origin])
            except ValueError as error:
                raise ValueError(f'{F[index]} {ORIGINS[origin]}: {error}') from error
            arm.append(h0)
            rows.extend(g0)
            errors.append(err)
        heads.append(np.stack(arm))
    return dict(heads=np.stack(heads), groups=np.concatenate(rows),
                offsets=np.r_[0, np.cumsum([len(a) for a in rows])],
                transitions=np.stack(transitions)), max(errors)


def batch(pos):
    folder, stamp, verify, source, z, signs, values = CURRENT
    lo, hi, old_head, _, _, old_groups, old_key = source[pos]
    dst = folder / 'batches' / f'{lo:05d}'
    receipt = dst / 'accepted.json'
    expected = dict(start=lo, stop=hi, stamp=stamp, arms=list(F[lo:hi]))
    if receipt.exists() and not verify:
        record = load(receipt)
        require(all(record[k] == v for k, v in expected.items())
                and set(record['files']) == {k+'.npy' for k in PART_ARRAYS}
                and all(hashfile(dst / k) == v for k, v in record['files'].items()),
                'P21c saved batch mismatch')
        return record['p21b_max_abs']
    cpu = time.process_time()
    data, error = piece_arrays((lo, hi), old_head, old_groups, old_key, z, signs, values)
    files = {k+'.npy': s.rs.stable_array(dst / (k+'.npy'), v, verify) for k, v in data.items()}
    expected.update(files=files, p21b_max_abs=error)
    if not receipt.exists() and not verify:
        put(receipt, dict(**expected, cpu=time.process_time()-cpu, sealed=time.time()))
    record = load(receipt)
    require(all(record[k] == v for k, v in expected.items()), 'P21c batch drift')
    return error


def anchors(heads, data):
    tiny = ov.groups()['P4.grid']
    tiny = tiny[(data['delta'][tiny] > 0) & (data['delta'][tiny] <= 1.e-6)]
    other = ov.REV[tiny]
    require(len(tiny) == 92 and np.unique(other).size == 92 and (other >= 0).all()
            and np.all(data['delta'][other] == -data['delta'][tiny]), 'P21b micro-delta pairs')
    low = heads[tiny, 0, 0]
    actual = float(np.mean(low[:, 1] - low[:, 0]))
    random = float(low[:, HEADS.index('expected_first')].mean())
    high_diff = data['metrics'][:, 0, 1, 0] - data['metrics'][:, 0, 0, 0]
    require(abs(actual - .0363744) < 1.e-6 and abs(high_diff[I['SC1769']] - .03767) < 5.e-5
            and abs(high_diff[I['CT4411']] + .00087) < 5.e-5, 'P21c input anchors')
    return dict(tiny_pairs=len(tiny), tiny_actual_first=actual, tiny_expected_first=random,
                focus_high_ap={k: float(high_diff[I[k]]) for k in ('SC1769', 'CT4411', 'CT4153')})


def tests():
    suite = unittest.defaultTestLoader.loadTestsFromName('test_high_metrics')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.testsRun >= 5 and result.wasSuccessful() and not result.skipped, 'P21c synthetic checks')


def producer(stamp, workers, verify):
    global CURRENT
    start = time.monotonic()
    z, data, queries, parent, population = inputs()
    source = tuple(tr.pieces(parent))
    require(tuple((row[0], row[1]) for row in source) == PIECES, 'P21b complete pieces')
    values, deletions, signs, diagnostic = high_endpoints(data)
    data.update(static_directions(data, values, deletions))
    data.update({f'omits_{name}': v for name, v in zip(GATES, deletions, strict=True)})
    payload = dict(stamp=stamp, population=population, policies=len(F), dataset=DS,
                   high_counts=[int(x.sum()) for x in data['gate']])
    parents = [run_dir(k).name for k in PARENTS]
    folder = run_dir(NAME) if verify else allocate(NAME, parents, **payload)
    config = load(folder / 'config.json')
    require(config['parents'] == parents and config['scope'] == payload
            and config['authorization'] == AUTH and config['run'] == folder.name, 'P21c scope binding')
    files = {k+'.npy': s.rs.stable_array(folder / (k+'.npy'), arr, verify) for k, arr in data.items()}
    s.rs.fixed(folder / 'queries.json', dict(population=population, rows=queries), verify)
    files['queries.json'] = hashfile(folder / 'queries.json')
    print('P21c endpoint and sklearn checks', diagnostic, flush=True)
    CURRENT = (folder, stamp, verify, source, z, signs, values)
    try:
        if workers == 1:
            errors = list(map(batch, range(len(PIECES))))
        else:
            with mp.get_context('fork').Pool(workers) as pool:
                errors = []
                for i, err in enumerate(pool.imap(batch, range(len(PIECES)))):
                    errors.append(err)
                    if i == 0 or (i+1) % 10 == 0 or i+1 == len(PIECES):
                        print('P21c pieces', i+1, len(PIECES), 'P21b max abs', max(errors), flush=True)
    finally:
        CURRENT = None
    heads, trans = (np.concatenate([read_array(folder / f'batches/{lo:05d}', k) for lo, _ in PIECES])
                    for k in ('heads', 'transitions'))
    a, b = ov.pairs()
    require(np.array_equal(trans[a], trans[b].swapaxes(-2, -1)), 'reverse pair transition table')
    diagnostic.update(anchors(heads, data), p21b_max_abs=max(errors), reverse_pairs=len(a))
    files.update({f'batches/{lo:05d}/accepted.json': hashfile(folder / f'batches/{lo:05d}/accepted.json')
                  for lo, _ in PIECES})
    require(check() == stamp, 'P21c seal drift')
    s.rs.fixed(folder / 'accepted.json', dict(**payload, files=files, diagnostics=diagnostic,
               run=folder.name, config=hashfile(folder / 'config.json')), verify)
    print('P21c accepted', folder, 'verify', verify, 'seconds', round(time.monotonic()-start, 1),
          diagnostic, flush=True)


def read_array(folder, k):
    return np.load(folder / (k+'.npy'), allow_pickle=False, mmap_mode='r')


class Evidence:
    """Read all direction estimates and resolve accepted groups and image omissions by direction."""

    def __init__(self, folder, stamp):
        self.folder = folder
        self.receipt = load(folder / 'accepted.json')
        rec = self.receipt
        cfg = load(folder / 'config.json')
        expected = {k+'.npy' for k in (*GLOBAL_ARRAYS, *(f'omits_{g}' for g in GATES))}
        expected.update({'queries.json', *(f'batches/{lo:05d}/accepted.json' for lo, _ in PIECES)})
        require(rec['stamp'] == stamp and rec['config'] == hashfile(folder / 'config.json')
                and rec['run'] == cfg['run'] == folder.name and cfg['authorization'] == AUTH
                and cfg['parents'] == [run_dir(k).name for k in PARENTS]
                and all(rec[k] == v for k, v in cfg['scope'].items()) and set(rec['files']) == expected
                and all(hashfile(folder / k) == v for k, v in rec['files'].items()), 'P21c readback receipts')
        for key in GLOBAL_ARRAYS:
            setattr(self, key, read_array(folder, key))
        query = load(folder / 'queries.json')
        self.queries = query['rows']
        require(query['population'] == rec['population']
                and keyset(self.queries) == rec['population']
                and np.array_equal(self.y, [row['gold'] for row in self.queries]), 'P21c query order')
        self.arms = F
        self.families = ov.groups()
        self.focus = ov.PAIRED
        self.reverse = ov.REV
        self.omits = tuple(read_array(folder, 'omits_'+g) for g in GATES)
        self._groups = {}
        self._starts = np.empty(len(F), dtype=np.int64)
        heads, transitions = [], []
        for lo, hi in PIECES:
            where = folder / f'batches/{lo:05d}'
            part = load(where / 'accepted.json')
            require(part['start'] == lo and part['stop'] == hi and part['arms'] == list(F[lo:hi])
                    and part['stamp'] == stamp and set(part['files']) == {k+'.npy' for k in PART_ARRAYS}
                    and all(hashfile(where / k) == v for k, v in part['files'].items()), 'P21c group batch')
            self._groups[lo] = (read_array(where, 'offsets'), read_array(where, 'groups'))
            self._starts[lo:hi] = lo
            heads.append(read_array(where, 'heads'))
            transitions.append(read_array(where, 'transitions'))
        self.heads = np.concatenate(heads)
        self.transitions = np.concatenate(transitions)

    def groups(self, arm, origin, mode):
        index = row_index(arm)
        lo = self._starts[index]
        offsets, groups = self._groups[lo]
        j = ((index-lo)*len(ORIGINS) + ORIGINS.index(origin))*len(MODES) + MODES.index(mode)
        return groups[offsets[j]:offsets[j+1]]

    def deletions(self, arm):
        index = row_index(arm)
        g = s.GATE[index]
        lo, hi = (s.NAMES[k][index] for k in ('low', 'high'))
        return np.flatnonzero(self.gate[g]), self.omits[g][[lo, hi]].swapaxes(0, 1)

    def raw_scores(self, arm, mode='original'):
        index = row_index(arm)
        gate = self.gate[s.GATE[index]]
        lo, hi = (s.NAMES[k][index] for k in ('low', 'high'))
        left = self.scores[:, lo]
        right = np.where(gate, self.scores[:, hi], left)
        joined = np.column_stack((left, right, self.scores[:, STATIC.index('AP192')]))
        require(mode in MODES, 'P21c score mode')
        return m.rounded(joined) if mode == 'rounded' else joined

    def direction(self, arm):
        i = row_index(arm)
        return dict(**P[F[i]], index=i, reverse=None if self.reverse[i] < 0 else F[self.reverse[i]],
                    delta=self.delta[i], heads=self.heads[i], metrics=self.metrics[i],
                    transitions=self.transitions[i], extrema=self.extrema[i],
                    extrema_query=self.extrema_query[i], omission_counts=self.omission_counts[i],
                    p21_w_vs=self.p21_w_vs[i], p21_w_mask=self.p21_w_mask[i],
                    p21_w_joint=self.p21_w_joint[i])


def row_index(arm):
    index = I[arm] if isinstance(arm, str) else int(arm)
    require(0 <= index < len(F) and (isinstance(arm, str) or index == arm), 'P21c direction index')
    return index


def open_results():
    s.install()
    return Evidence(run_dir(NAME), check())


def run(mode, workers, verify):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and workers >= 1
            and (not verify or mode == 'run'), 'P21c CPU invocation')
    if mode == 'test':
        tests()
        return
    s.install()
    if mode == 'check':
        print('P21c checked', check(), flush=True)
        return
    tests()
    if not verify:
        LOCK.parent.mkdir(parents=True, exist_ok=True)
    process_lock = nullcontext() if verify else LOCK.with_name('writer.lock').open('a')
    with process_lock as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == 'seal':
            require(not LOCK.exists() and not (R/'control'/(NAME+'-id')).exists(), 'P21c already sealed')
            frozen = spec()
            require(spec() == frozen, 'P21c seal inputs changed')
            put(LOCK, dict(spec=frozen, stamp=digest(frozen), sealed=time.time()), pretty=True)
            print('P21c sealed', check(), flush=True)
        else:
            producer(check(), workers, verify)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('mode', choices=('test', 'seal', 'check', 'run'))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.mode, args.workers, args.verify)

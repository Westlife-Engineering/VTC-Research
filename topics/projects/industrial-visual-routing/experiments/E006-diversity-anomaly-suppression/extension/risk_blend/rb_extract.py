"""Extract replay arrays from signed P30 signals using only sparse CPU reads."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import json
import multiprocessing as mp
import shutil
import time

import numpy as np

import rb_data as t
import rb_run as upstream
from rb_compact import FULL, PANEL, RAW, fingerprint
from rb_data import ARMS, CHUNKS, DS, HERE, K, M, NAMES, ROOT, V, co, hashfile, require

DEST = ROOT / 'extract'
PHASES = ('cal', 'test')
SPLIT_FIELDS = tuple(f'{phase}-{d}' for phase, d in t.SPLITS)
COUNTS = tuple(co.DESCRIPTION)
RANKS = tuple(co.RANKS)
MINIMUM = ('micro_tp_margin', 'fp_margin', 'auc_margin')
LABELS = {
    'direction_id': ('index', np.int32),
    'direction_arm': ('arm', str),
    'direction_low': ('low', str),
    'direction_high': ('high', str),
    'direction_opposite': ('opposite', np.int32),
    'direction_single': ('single', np.bool_),
    'direction_changes': ('changes', str),
}
PIECE_FIELDS = (
    'counts', 'runs', 'segments', 'fixed', 'line', 'state', 'drop_fp', 'drop_both',
    *(f'{d}_{key}' for d in DS for key in ('counts', 'rank', 'fixed')),
    V + '_min', M + '_min',
)
FIELDS = (
    *LABELS, 'joint', 'thresholds', 'fixed_state', *SPLIT_FIELDS, *PIECE_FIELDS,
    'left', 'right', 'U', 'cal_U', 'test_U',
)
AXIS_FIELDS = ('joint', *DS, 'thresholds', 'fixed', *SPLIT_FIELDS)
ENDPOINT_PANELS = [PANEL.index(key) for key in ('AP192', 'previous', 'host21')]
INDEX = {name: i for i, name in enumerate(NAMES)}
PIECE_NAMES = {str(a) for a, _ in CHUNKS}
STAT_FIELDS = {*PANEL, 'states', 'ties0', 'ties1', 'flips0', 'flips1',
               'duplicates', 'matches', 'bytes'}
OWNER = None


def signed_json(path, expected=None):
    payload = path.read_bytes()
    proof = t.sha(payload)
    require(expected is None or proof == expected, 'receipt hash ' + str(path))
    return json.loads(payload), proof


def match_file(path, proof, size=None):
    require((size is None or path.stat().st_size == size) and hashfile(path) == proof,
            'archive hash ' + str(path))


def authenticate(full):
    stamp = upstream.check()
    base = t.run_dir(t.TAG)
    inputs, inputs_hash = signed_json(base / 'inputs.json')
    config, config_hash = signed_json(base / 'config.json', inputs['config'])
    require(inputs['stamp'] == stamp and inputs['run'] == config['run'] == base.name
            and config['tag'] == t.TAG and config['authorization'] == t.AUTH
            and config['parents'] == [t.run_dir(tag).name for tag in (t.rd.TAG, t.cd.TAG)]
            and config['scope'] == dict(stamp=stamp, directions=len(ARMS), signals=len(NAMES)),
            'P30 signed input scope')
    tables = inputs['tables']
    require(set(tables) == {'directions', 'concentration', 'normal'}, 'P30 input tables')
    for key, rec in tables.items():
        match_file(t.OUT / (key + '.csv'), rec['sha256'], rec['bytes'])
    roster = t.roster()
    require(t.checked_csv(t.OUT / 'directions.csv', roster, True) == tables['directions'],
            'P30 direction labels')
    labels = {
        key: np.asarray([int(row[field]) if dtype is np.bool_ else row[field] for row in roster],
                        dtype=dtype)
        for key, (field, dtype) in LABELS.items()
    }
    lengths = {}
    for phase, d in t.SPLITS:
        _, rows = t.cohort(d, phase)
        require(t.keyset(rows) == inputs['datasets'][d][phase], f'P30 {phase} {d} sample order')
        lengths[f'{phase}-{d}'] = len(rows)
    require(sum(lengths.values()) == 16399, 'P30 split coverage')

    scripts = {name: hashfile(HERE / name) for name in ('rb_extract.py', 'test_rb_extract.py')}
    design = dict(run=base.name, stamp=stamp, inputs=inputs_hash, config=config_hash,
                  scripts=scripts, directions=tables['directions'], panels=list(PANEL),
                  datasets=list(DS), image_counts=lengths, fields=list(FIELDS),
                  counts=list(COUNTS), rank=list(RANKS), minimum=list(MINIMUM),
                  intervals='left-open, right-closed', U='calibration plus test images')
    accepted = accepted_hash = specs = None
    if full:
        accepted, accepted_hash = signed_json(base / 'accepted.json')
        require(accepted['stamp'] == stamp and accepted['run'] == base.name
                and accepted['inputs'] == inputs_hash and set(accepted['signals']) == set(NAMES)
                and set(accepted['stats']) == STAT_FIELDS, 'P30 aggregate receipt')
        table = accepted['table']
        match_file(t.OUT / 'signals.csv', table['sha256'], table['bytes'])
        rows = t.csv_rows(t.OUT / 'signals.csv')
        require(tuple(row['name'] for row in rows) == NAMES and table['rows'] == len(NAMES),
                'P30 signed signal table')
        specs = {row['name']: row for row in rows}
    return base, design, labels, accepted, accepted_hash, specs


def verify_axes(axis, spec, lengths):
    """Read FP64 score axes and rebuild their tied thresholds and native projections."""
    joint = axis['joint']
    for field in SPLIT_FIELDS:
        scores = axis[field]
        require(scores.dtype == np.float64 and scores.shape == (lengths[field],)
                and np.isfinite(scores).all(), 'P30 image scores ' + field)
    require(t.digest([t.sha(axis[key].tobytes()) for key in SPLIT_FIELDS]) == spec['score'],
            'P30 image score hash')
    for d in DS:
        expected = np.r_[np.unique(np.r_[axis['cal-' + d], axis['test-' + d]]), np.inf]
        require(axis[d].dtype == np.float64 and np.array_equal(axis[d], expected)
                and len(expected) == spec[d], 'P30 native axis ' + d)
    expected = np.unique(np.concatenate([axis[d] for d in DS]))
    require(joint.dtype == np.float64 and np.array_equal(joint, expected)
            and len(joint) == spec['shared'] and spec['states'] == len(joint) * len(ARMS),
            'P30 joint axis')
    levels = np.asarray(t.LEVELS) * np.sqrt(1 + spec['alpha'] ** 2)
    if spec['kind'] == 'raw':
        levels = levels[:0]
    require(axis['thresholds'].dtype == np.float64 and np.array_equal(axis['thresholds'], levels)
            and axis['fixed'].dtype == np.int64
            and np.array_equal(axis['fixed'], np.searchsorted(joint, levels)), 'P30 fixed axis')
    return {d: np.searchsorted(axis[d], joint) for d in DS}


def signal_source(source, name):
    base, design, _, accepted, _, specs = source
    folder = base / 'signals' / name
    parent = accepted['signals'][name] if accepted is not None else None
    rec, proof = signed_json(folder / 'accepted.json', parent)
    i = INDEX[name]
    spec = rec['spec']
    require(rec['stamp'] == design['stamp'] and rec['signal'] == spec['name'] == name
            and spec['index'] == i and (spec['kind'], spec['risk'], spec['code'], spec['alpha'])
            == t.SIGNALS[i] and set(rec['pieces']) == PIECE_NAMES
            and set(rec['stats']) == STAT_FIELDS, 'P30 signal receipt ' + name)
    if specs is not None:
        require({k: str(v) for k, v in spec.items()} == specs[name], 'P30 signal table ' + name)
    axes = folder / 'axes.npz'
    match_file(axes, rec['axis'])
    with np.load(axes, allow_pickle=False) as archive:
        require(set(archive.files) == set(AXIS_FIELDS), 'P30 axes fields ' + name)
        axis = {key: archive[key] for key in AXIS_FIELDS}
    native = verify_axes(axis, spec, design['image_counts'])
    return folder, rec, proof, axis, native


def piece_receipt(folder, rec, first, stop):
    path = folder / f'{first:04}.npz'
    scope = {key: rec[key] for key in ('stamp', 'signal', 'axis')}
    entry, _ = signed_json(path.with_suffix('.json'), rec['pieces'][str(first)])
    require(entry['scope'] == dict(**scope, first=first, stop=stop)
            and set(entry['stats']) == STAT_FIELDS, 'P30 shard scope ' + str(path))
    match_file(path, entry['file'], entry['stats']['bytes'])
    return path, entry


def interval_points(segments, size, panel):
    """Pack (line, state) as line * size + state for one panel's maximal intervals."""
    line, _, start, stop = segments[segments[:, 1] == panel].astype(np.int64).T
    length = stop - start + 1
    end = np.cumsum(length)
    offset = line * size + start - (end - length)
    return np.repeat(offset, length) + np.arange(length.sum(), dtype=np.int64)


def fixed_bitmap(segments, fixed_state, n):
    bitmap = np.zeros((n, len(fixed_state)), np.uint32)
    line, panel, start, stop = segments.T
    bits = np.left_shift(np.uint32(1), panel.astype(np.uint32))
    for j, state in enumerate(fixed_state):
        take = (start <= state) & (state <= stop)
        np.bitwise_or.at(bitmap[:, j], line[take], bits[take])
    return bitmap


def verify_segments(segments, counts, runs, bitmap, axis, n, stats):
    size = len(axis['joint'])
    require(segments.dtype == np.uint16 and segments.ndim == 2 and segments.shape[1] == 4,
            'P30 segment schema')
    line, panel, start, stop = segments.astype(np.int32).T
    require(np.all((line < n) & (panel < len(PANEL)) & (start <= stop) & (stop < size))
            and np.all(np.isin(panel, ENDPOINT_PANELS) | ((start > 0) & (stop < size - 1))),
            'P30 segment bounds')
    key = line * len(PANEL) + panel
    require(np.all((key[1:] > key[:-1]) | ((key[1:] == key[:-1]) & (start[1:] > stop[:-1] + 1))),
            'P30 segment order and maximality')
    rebuilt = np.zeros((n, len(PANEL)), np.int32)
    events = np.zeros_like(rebuilt)
    np.add.at(rebuilt, (line, panel), stop - start + 1)
    np.add.at(events, (line, panel), 1)
    require(counts.dtype == runs.dtype == np.uint16 and np.array_equal(counts, rebuilt)
            and np.array_equal(runs, events)
            and np.array_equal(rebuilt.sum(0), [stats[p] for p in PANEL])
            and stats['states'] == n * size, 'P30 segment totals')
    require(bitmap.dtype == np.uint32
            and np.array_equal(bitmap, fixed_bitmap(segments, axis['fixed'], n)), 'P30 fixed bitmap')


def decode_counts(step, alarms, n, size, point):
    """Use binary search on run starts, without allocating a direction × state tensor."""
    require(step.dtype == np.int32 and step.ndim == 1 and len(step) >= n
            and np.all(step[1:] > step[:-1]) and step[-1] < n * size
            and np.array_equal(step[step % size == 0], np.arange(n) * size)
            and alarms.dtype == np.int16 and alarms.shape == (len(step), len(COUNTS))
            and (alarms >= 0).all(), 'P30 count runs')
    return alarms[np.searchsorted(step, point, side='right') - 1]


def read_piece(archive, axis, native, entry, first, stop):
    n, size = stop - first, len(axis['joint'])
    counts, runs, segments, fixed = (archive[key] for key in ('counts', 'runs', 'segments', 'fixed'))
    verify_segments(segments, counts, runs, fixed, axis, n, entry['stats'])

    raw_line, raw_state = archive['line'], archive['state']
    raw = interval_points(segments, size, RAW)
    require(raw_line.dtype == raw_state.dtype == np.uint16 and raw_line.shape == raw_state.shape
            and np.array_equal(raw, raw_line.astype(np.int64) * size + raw_state)
            and all(fingerprint(v) == entry['hashes'][key]
                    for key, v in (('line', raw_line), ('state', raw_state))), 'P30 original winners')
    full = interval_points(segments, size, FULL)
    take = np.searchsorted(raw, full)
    require(np.all(take < len(raw)) and np.array_equal(raw[take], full), 'P30 intersection coverage')
    line, state = raw_line[take], raw_state[take]
    segments[:, 0] += first
    out = dict(counts=counts, runs=runs, segments=segments, fixed=fixed,
               line=line + first, state=state)

    fixed_state = axis['fixed']
    fixed_row = np.arange(n, dtype=np.int64)[:, None]
    for d in DS:
        steps, alarms = archive[d + '_step'], archive[d + '_alarms']
        rank = archive[d + '_ranks']
        at = native[d][state]
        grid = native[d][fixed_state]
        observed = archive[d + '_fixed']
        expected = decode_counts(steps, alarms, n, len(axis[d]),
                                 fixed_row * len(axis[d]) + grid)
        require(rank.dtype == np.float64 and rank.shape == (len(raw), len(RANKS))
                and observed.dtype == np.float64
                and observed.shape == (n, len(fixed_state), len(COUNTS) + len(RANKS))
                and np.array_equal(observed[..., :len(COUNTS)], expected)
                and np.isfinite(rank).all() and np.isfinite(observed).all(), 'P30 native readout ' + d)
        readings = alarms[np.searchsorted(steps, line.astype(np.int64) * len(axis[d]) + at,
                                          side='right') - 1]
        for j, native_state in enumerate(grid):
            is_fixed = at == native_state
            require(np.array_equal(rank[take[is_fixed]],
                                   observed[line[is_fixed], j, len(COUNTS):]), 'P30 fixed rank ' + d)
        out.update({d + '_counts': readings, d + '_rank': rank[take], d + '_fixed': observed})

    minima = {}
    for d in (V, M):
        val, missed = archive[d + '_minimum'], archive[d + '_missed']
        require(val.dtype == np.float64 and val.shape == (len(full), len(MINIMUM))
                and missed.dtype == np.uint16 and missed.shape == raw.shape and not missed[take].any()
                and np.isfinite(val).all() and t.pr.rs.ok(val).all()
                and np.array_equal(val[:, :2], np.rint(val[:, :2])), 'P30 omission minimum ' + d)
        minima[d] = val
        out[d + '_min'] = val
    out['drop_fp'] = (minima[V][:, 1] >= 1) & (minima[M][:, 1] >= 1)
    out['drop_both'] = out['drop_fp'] & (minima[V][:, 0] >= 2) & (minima[M][:, 0] >= 2)
    # Use shard-local coordinates to reconcile decisions with the source segments.
    for key in ('drop_fp', 'drop_both'):
        observed = interval_points(segments, size, PANEL.index(key)) - first * size
        require(np.array_equal(full[out[key]], observed), 'P30 omission segment ' + key)
    return out


def point_axes(axis, state):
    joint = axis['joint']
    right = joint[state]
    left = np.r_[-np.inf, joint][state]
    used = {}
    for phase in PHASES:
        split = [np.sort(axis[f'{phase}-{d}']) for d in DS]
        used[phase] = np.stack([len(scores) - np.searchsorted(scores, right) for scores in split],
                               axis=1).astype(np.int32)
    return dict(left=left, right=right, U=used['cal'].sum(1, dtype=np.int32)
                + used['test'].sum(1, dtype=np.int32), cal_U=used['cal'], test_U=used['test'])


def build(source, name):
    folder, rec, proof, axis, native = signal_source(source, name)
    totals = Counter()
    shards = []
    for first, stop in CHUNKS:
        path, entry = piece_receipt(folder, rec, first, stop)
        with np.load(path, allow_pickle=False) as archive:
            shards.append(read_piece(archive, axis, native, entry, first, stop))
        totals.update(entry['stats'])
    require(dict(totals) == rec['stats'] and rec['stats']['states'] == rec['spec']['states'],
            'P30 signal totals ' + name)
    out = dict(source[2], joint=axis['joint'], thresholds=axis['thresholds'], fixed_state=axis['fixed'],
               **{key: axis[key] for key in SPLIT_FIELDS})
    out.update({key: np.concatenate([part[key] for part in shards]) for key in PIECE_FIELDS})
    out.update(point_axes(axis, out['state']))
    require(set(out) == set(FIELDS) and len(out['line']) == totals['spare_iso_omit']
            and len(out['counts']) == len(ARMS), 'P30 extraction fields and coverage ' + name)
    origin = dict(receipt=proof, axis=rec['axis'], pieces=rec['pieces'])
    return {key: out[key] for key in FIELDS}, origin, rec['stats']


def read(name, receipt, fields=None):
    """Read selected arrays from a signal archive bound to the directory receipt."""
    record = receipt['grid'][name]
    saved, _ = signed_json(DEST / (name + '.json'), record['receipt'])
    require(saved['name'] == name and saved['design'] == t.digest(receipt['design'])
            and all(saved[k] == record[k] for k in ('sha256', 'bytes', 'states', 'segments', 'source')),
            'P30 extracted signal receipt ' + name)
    path = DEST / (name + '.npz')
    match_file(path, record['sha256'], record['bytes'])
    with np.load(path, allow_pickle=False) as archive:
        require(tuple(archive.files) == FIELDS, 'P30 extracted fields ' + name)
        return {key: archive[key] for key in (FIELDS if fields is None else fields)}


def check():
    """Return the extraction directory and its receipt, bound to the current signed P30 run."""
    _, design, _, accepted, parent, _ = authenticate(True)
    receipt, _ = signed_json(DEST / 'accepted.json')
    grid = receipt['grid']
    require(receipt['design'] == design and receipt['source'] == parent
            and set(grid) == set(NAMES) and receipt['stats'] == accepted['stats']
            and all(grid[name]['source']['receipt'] == accepted['signals'][name] for name in NAMES)
            and sum(entry['states'] for entry in grid.values()) == accepted['stats']['spare_iso_omit'],
            'P30 extraction directory receipt')
    return DEST, receipt


def worker(name):
    source, design_hash, verify = OWNER
    start = time.monotonic()
    arrays, origin, stats = build(source, name)
    path = DEST / (name + '.npz')
    if not verify:
        require(shutil.disk_usage(ROOT).free > 10 * 2**30 and time.time() < t.cd.END, 'disk or time')
    proof = t.p.compress(path, arrays, verify)
    row = dict(source=origin, sha256=proof, bytes=path.stat().st_size,
               states=len(arrays['line']), segments=len(arrays['segments']))
    manifest = path.with_suffix('.json')
    t.s.rs.fixed(manifest, dict(**row, name=name, design=design_hash), verify)
    return name, dict(**row, receipt=hashfile(manifest)), stats, round(time.monotonic() - start, 2)


def run(workers, verify, signals, smoke):
    global OWNER
    t.install()
    full = signals is None and smoke is None
    source = authenticate(full)
    if smoke is not None:
        for name in smoke:
            start = time.monotonic()
            arrays, evidence, stats = build(source, name)
            print('smoke passed', name, len(evidence['pieces']), len(arrays['segments']),
                  {key: stats[key] for key in ('states', 'raw', 'spare_iso_omit', 'drop_fp', 'drop_both')},
                  round(time.monotonic() - start, 2), flush=True)
        return

    if not verify:
        DEST.mkdir(exist_ok=True, parents=True)
    names = NAMES if full else signals
    _, design, _, accepted, parent, _ = source
    with (DEST / 'run.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        OWNER = source, t.digest(design), verify
        grid = {}
        totals = Counter()
        try:
            with mp.get_context('fork').Pool(min(workers, len(names))) as pool:
                for i, (name, row, stats, seconds) in enumerate(pool.imap_unordered(worker, names), 1):
                    grid[name] = row
                    totals.update(stats)
                    if i <= 10 or i % 25 == 0 or i == len(names):
                        print('extracted', i, len(names), name, row['states'], row['bytes'], seconds, flush=True)
        finally:
            OWNER = None
        if full:
            require(set(grid) == set(NAMES) and dict(totals) == accepted['stats']
                    and hashfile(source[0] / 'accepted.json') == parent, 'P30 aggregate extraction coverage')
            t.s.rs.fixed(DEST / 'accepted.json', dict(design=design, source=parent, grid=grid,
                                                     stats=dict(totals)), verify)
            print('accepted', verify, parent, dict(totals), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--verify', action='store_true', help='rebuild and compare existing archives')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', nargs='*', metavar='RBNNNN', help='authenticate and extract in memory')
    mode.add_argument('--signal', nargs='+', metavar='RBNNNN', help='extract named signed signals')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.smoke is not None and args.verify:
        parser.error('--verify compares files and requires an extraction')
    smoke = (args.smoke or ['RB0001', 'RB0693']) if args.smoke is not None else None
    subset = smoke if smoke is not None else args.signal
    if subset is not None and (len(set(subset)) != len(subset) or any(name not in INDEX for name in subset)):
        parser.error('provide unique P30 signal names from RB0001 through RB2838')
    run(args.workers, args.verify, args.signal, smoke)

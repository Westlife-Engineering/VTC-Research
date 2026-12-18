"""Authenticate signed P31 axes and extract complete intersections and fixed-level readouts."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np

import rg_data as t
import rg_run as upstream
from rg_compact import WIDE_KEYS
from rg_data import ACTIONS, CHUNKS, DS, FULL, HERE, K, M, NAMES, PANEL, RAW, ROOT, V, hashfile, require
from rb_compact import fingerprint
from rb_extract import fixed_bitmap, interval_points, match_file, point_axes, signed_json

DEST = ROOT / 'extract'
COUNTS = tuple(t.co.DESCRIPTION)
RANKS = tuple(t.co.RANKS)
MINIMUM = ('micro_tp_margin', 'fp_margin', 'auc_margin')
PRODUCTS = {V: 12, M: 15}
SPLIT_FIELDS = tuple(f'{phase}-{d}' for phase, d in t.SPLITS)
MASK_FIELDS = tuple(f'{key}-concentrated' for key in SPLIT_FIELDS)
AXIS_FIELDS = ('joint', *DS, 'thresholds', 'fixed', *SPLIT_FIELDS, *MASK_FIELDS)
PIECE_FIELDS = (
    'counts', 'runs', 'segments', 'fixed', *WIDE_KEYS,
    'line', 'state', 'first', 'last', 'drop_fp', 'drop_both',
    *(f'{d}_{key}' for d in DS for key in ('counts', 'rank', 'fixed')),
    *(f'{d}_minimum' for d in PRODUCTS),
)
FIELDS = (
    'joint', 'thresholds', 'fixed_state', *SPLIT_FIELDS, *MASK_FIELDS, *PIECE_FIELDS,
    'left', 'right', 'U', 'cal_U', 'test_U',
)
ARCHIVE_FIELDS = (
    'line', 'state', 'drop_fp', 'drop_both', 'counts', 'runs', 'fixed', 'segments',
    'raw_line', 'raw_state', 'joint_first', 'joint_values', *WIDE_KEYS,
    *(f'{d}_{key}' for d in DS for key in ('step', 'alarms', 'counts', 'rank', 'fixed', 'first', 'values')),
    *(f'{d}_{key}' for d in PRODUCTS for key in ('minimum', 'missed')),
)
FINGERPRINT_ONLY = (*(f'{d}_rank' for d in DS), *(f'{d}_held' for d in PRODUCTS))
NATIVE_HASHES = (
    'line', 'state', 'diagnoses', 'joint_first', 'joint_values', *FINGERPRINT_ONLY,
    *(f'{d}_{key}' for d in DS for key in ('counts', 'first', 'values')),
    *(f'{d}_retained' for d in PRODUCTS),
)
INDEX = {name: i for i, name in enumerate(NAMES)}
KEYS = {str(first) for first, _ in CHUNKS}
STAT_FIELDS = {*PANEL, 'states', 'ties0', 'ties1', 'flips0', 'flips1', 'bytes'}
SCOPE = ('stamp', 'key', 'axis')
ROW_FIELDS = ('source', 'sha256', 'bytes', 'states', 'segments')
EARLY = ('RG0001', 'RG0002', 'RG0056')
OWNER = None


def authenticate(full):
    stamp = upstream.check()
    base = t.run_dir(t.TAG)
    accepted = accepted_hash = specs = None
    if full:
        accepted, accepted_hash = signed_json(base / 'accepted.json')
        require(accepted['stamp'] == stamp and accepted['run'] == base.name
                and set(accepted['signals']) == set(NAMES)
                and set(accepted['stats']) == STAT_FIELDS, 'P31 aggregate receipt')
        table = accepted['table']
        match_file(t.OUT / 'signals.csv', table['sha256'], table['bytes'])
        rows = t.csv_rows(t.OUT / 'signals.csv')
        require(tuple(row['name'] for row in rows) == NAMES and table['rows'] == len(NAMES),
                'P31 signed signal table')
        specs = {row['name']: row for row in rows}
    inputs, inputs_hash = signed_json(base / 'inputs.json', accepted['inputs'] if full else None)
    config, config_hash = signed_json(base / 'config.json', inputs['config'])
    require(inputs['stamp'] == stamp and inputs['run'] == config['run'] == base.name
            and config['tag'] == t.TAG and config['authorization'] == t.AUTH
            and config['parents'] == [t.run_dir(tag).name for tag in upstream.PARENTS]
            and config['scope'] == dict(stamp=stamp, directions=len(ACTIONS), signals=len(NAMES)),
            'P31 signed input scope')
    tables = inputs['tables']
    require(set(tables) == {'directions', 'quantiles'}, 'P31 signed input tables')
    for key, rec in tables.items():
        match_file(t.OUT / (key + '.csv'), rec['sha256'], rec['bytes'])
    require(t.checked_csv(t.OUT / 'directions.csv', t.labels(), True) == tables['directions']
            and len(t.csv_rows(t.OUT / 'quantiles.csv')) == tables['quantiles']['rows'] == 280,
            'P31 direction and quantile table coverage')

    lengths = {}
    for phase, d in t.SPLITS:
        categories, rows = t.cohort(d, phase)
        require(t.keyset(rows) == inputs['datasets'][d][phase]
                and sorted(categories) == inputs['datasets'][d]['cats'],
                f'P31 {phase} {d} sample order')
        lengths[f'{phase}-{d}'] = len(rows)
    require((len(NAMES), len(ACTIONS), len(PANEL), len(t.LEVELS), sum(lengths.values()))
            == (672, 540, 21, 11, 16399), 'P31 planned coverage')

    scripts = {name: hashfile(HERE / name) for name in
               ('rg_extract.py', 'test_rg_extract.py', '../risk_blend/rb_extract.py')}
    design = dict(run=base.name, stamp=stamp, inputs=inputs_hash, config=config_hash,
                  scripts=scripts, tables=tables, panels=list(PANEL), controls=list(t.REF),
                  datasets=list(DS), image_counts=lengths, fields=list(FIELDS), counts=list(COUNTS),
                  rank=list(RANKS), minimum=list(MINIMUM), fixed_levels=list(t.LEVELS),
                  segments=['line', 'panel', 'first', 'last'], ranges='closed state indexes',
                  intervals='left-open, right-closed for the risk threshold',
                  fingerprint_only=list(FINGERPRINT_ONLY))
    return base, design, accepted, accepted_hash, specs


def verify_axes(axis, spec, lengths):
    for field, cut in zip(SPLIT_FIELDS, MASK_FIELDS, strict=True):
        scores, mask = axis[field], axis[cut]
        require(scores.dtype == np.float64 and scores.shape == (lengths[field],)
                and np.isfinite(scores).all() and mask.dtype == np.bool_ and mask.shape == scores.shape,
                'P31 image scores and masks ' + field)
    masks = [axis[key] for key in MASK_FIELDS]
    require(sum(int(mask.sum()) for mask in masks) == spec['concentrated']
            and t.digest([t.sha(mask.tobytes()) for mask in masks]) == spec['bits'],
            'P31 concentration bit hash')
    for d in DS:
        expected = np.r_[np.unique(np.r_[axis['cal-' + d], axis['test-' + d]]), np.inf]
        require(axis[d].dtype == np.float64 and np.array_equal(axis[d], expected)
                and len(expected) == spec[d], 'P31 native axis ' + d)
    joint = axis['joint']
    expected = np.unique(np.concatenate([axis[d] for d in DS]))
    require(joint.dtype == np.float64 and np.array_equal(joint, expected)
            and len(joint) == spec['shared'] and spec['states'] == len(joint) * len(ACTIONS),
            'P31 joint axis')
    levels = np.asarray(t.LEVELS)
    require(axis['thresholds'].dtype == np.float64 and np.array_equal(axis['thresholds'], levels)
            and axis['fixed'].dtype == np.int64
            and np.array_equal(axis['fixed'], np.searchsorted(joint, levels)), 'P31 fixed axis')
    return {d: np.searchsorted(axis[d], joint) for d in DS}


def signal_source(source, name):
    base, design, accepted, _, specs = source
    folder = base / 'signals' / name
    rec, proof = signed_json(folder / 'accepted.json',
                             accepted['signals'][name] if accepted is not None else None)
    i, spec = INDEX[name], rec['spec']
    require(rec['stamp'] == design['stamp'] and rec['key'] == spec['name'] == name and spec['index'] == i
            and (spec['risk'], spec['code'], spec['rule'], spec['threshold']) == t.SETTINGS[i]
            and set(rec['pieces']) == KEYS and set(rec['stats']) == STAT_FIELDS,
            'P31 signal receipt ' + name)
    if specs is not None:
        require({k: str(v) for k, v in spec.items()} == specs[name], 'P31 signal table ' + name)
    path = folder / 'axes.npz'
    match_file(path, rec['axis'])
    with np.load(path, allow_pickle=False) as archive:
        require(set(archive.files) == set(AXIS_FIELDS), 'P31 axis fields ' + name)
        axis = {key: archive[key] for key in AXIS_FIELDS}
    native = verify_axes(axis, spec, design['image_counts'])
    return folder, rec, proof, axis, native


def piece_receipt(folder, rec, first, stop):
    path = folder / f'{first:04}.npz'
    scope = {key: rec[key] for key in SCOPE}
    entry, _ = signed_json(path.with_suffix('.json'), rec['pieces'][str(first)])
    require(entry['scope'] == dict(**scope, first=first, stop=stop)
            and set(entry['stats']) == STAT_FIELDS and set(entry['hashes']) == set(NATIVE_HASHES),
            'P31 shard scope ' + str(path))
    match_file(path, entry['sha256'], entry['stats']['bytes'])
    return path, entry


def verify_segments(segments, counts, runs, bitmap, axis, n, stats):
    size = len(axis['joint'])
    require(segments.dtype == np.uint16 and segments.ndim == 2 and segments.shape[1] == 4,
            'P31 segment schema')
    line, panel, first, last = segments.astype(np.int32).T
    require(np.all((line < n) & (panel < len(PANEL)) & (first <= last) & (last < size)),
            'P31 segment bounds')
    key = line * len(PANEL) + panel
    require(np.all((key[1:] > key[:-1]) | ((key[1:] == key[:-1]) & (first[1:] > last[:-1] + 1))),
            'P31 segment order and maximality')
    rebuilt = np.zeros((n, len(PANEL)), np.int32)
    events = np.zeros_like(rebuilt)
    np.add.at(rebuilt, (line, panel), last - first + 1)
    np.add.at(events, (line, panel), 1)
    require(counts.dtype == runs.dtype == np.uint16 and np.array_equal(counts, rebuilt)
            and np.array_equal(runs, events) and np.array_equal(rebuilt.sum(0), [stats[p] for p in PANEL])
            and stats['states'] == n * size, 'P31 segment totals')
    require(bitmap.dtype == np.uint32 and np.array_equal(bitmap, fixed_bitmap(segments, axis['fixed'], n)),
            'P31 fixed bitmap')


def verify_fingerprint(hashes, name, array):
    require(hashes[name] == fingerprint(array), 'P31 native fingerprint ' + name)


def check_descriptor(record, dtype, shape, key):
    proof = record['sha256']
    require(record == dict(dtype=np.dtype(dtype).str, shape=list(shape), sha256=proof)
            and len(proof) == 64 and all(ch in '0123456789abcdef' for ch in proof),
            'P31 native fingerprint descriptor ' + key)


def verify_encoding(starts, values, n, size, dtype, width):
    require(starts.dtype == np.int32 and starts.ndim == 1 and len(starts) >= n
            and np.all(starts[1:] > starts[:-1]) and starts[-1] < n * size
            and np.array_equal(starts[starts % size == 0], np.arange(n) * size)
            and values.dtype == dtype and values.shape == (len(starts), width),
            'P31 run encoding')
    require(np.all((starts[1:] % size == 0) | np.any(values[1:] != values[:-1], axis=1)),
            'P31 run encoding maximality')
    return np.diff(starts, append=n * size)


def contains(segments, size, panel, points):
    """Test sorted flattened line/state points against one panel's closed intervals."""
    line, _, first, last = segments[segments[:, 1] == panel].astype(np.int64).T
    begin, end = line * size + first, line * size + last
    take = np.searchsorted(begin, points, side='right')
    return (take > 0) & (points <= np.r_[-1, end][take])


def observed(segments, panel):
    return segments[segments[:, 1] == panel][:, [0, 2, 3]]


def native_summary(archive, segments, hashes, n, size, raw):
    starts, values = archive['joint_first'], archive['joint_values']
    spans = verify_encoding(starts, values, n, size, np.uint32, 4)
    for key, val in (('joint_first', starts), ('joint_values', values)):
        verify_fingerprint(hashes, key, val)
    bits = values[:, 3]
    mask = values[:, :3]
    require((bits <= t.ev.FULL).all() and (mask <= t.p.ALL).all(), 'P31 joint mask width')
    group = np.column_stack([(bits & selector) == selector for selector in t.ev.GROUPS.values()])
    require(np.array_equal(group, (mask & 1) != 0)
            and np.array_equal((mask & t.p.BOTH) == t.p.BOTH, mask == t.p.ALL),
            'P31 joint mask identity')
    only = t.store.summary.ONE_HOST
    gates = np.column_stack((group, (bits & only) == only))
    encoded = t.prev.segments(gates, starts, size)
    for local, name in enumerate(('AP192', 'previous', 'raw', 'host21')):
        expect = encoded[encoded[:, 1] == local][:, [0, 2, 3]]
        require(np.array_equal(observed(segments, PANEL.index(name)), expect),
                'P31 joint segments ' + name)

    snap = np.searchsorted(starts, raw, side='right') - 1
    rules = t.ev.pop(values[snap, 2])
    rows = starts // size
    loc = np.flatnonzero(starts % size == 0)
    control = np.add.reduceat(((bits[:, None] & t.ev.BITS) != 0) * spans[:, None], loc, axis=0)
    histogram = np.bincount(rows * 25 + t.ev.pop(bits), weights=spans, minlength=n * 25).reshape(n, 25)
    return rules, dict(control=control, histogram=histogram)


def verify_diagnostics(archive, segments, counts, hashes, n, size, raw, raw_line, full_take):
    rules, totals = native_summary(archive, segments, hashes, n, size, raw)
    diagnoses = np.column_stack([contains(segments, size, PANEL.index(key), raw) for key in t.co.FILTERS])
    panels = [PANEL.index(key) for key in t.co.FILTERS]
    require(np.array_equal(diagnoses.sum(0), counts[:, panels].sum(0)), 'P31 diagnostic raw subset')
    verify_fingerprint(hashes, 'diagnoses', diagnoses)
    passed = {}
    for d, products in PRODUCTS.items():
        missed = archive[d + '_missed']
        require(missed.dtype == np.uint16 and missed.shape == raw.shape
                and (missed < (1 << products)).all(), 'P31 deletion masks ' + d)
        passed[d] = (missed[:, None] & (1 << np.arange(products, dtype=np.uint16))) == 0
        verify_fingerprint(hashes, d + '_retained', passed[d].sum(1).astype(np.uint8))
        check_descriptor(hashes[d + '_held'], np.float64, (len(raw), products, len(MINIMUM)), d + '_held')
    retained = np.column_stack([passed[d] for d in PRODUCTS])
    count = retained.sum(1)
    raw_ok, all12, spare, iso, omit = diagnoses[:, :5].T
    spare_iso, full = diagnoses[:, [7, 11]].T
    require(raw_ok.all() and np.array_equal(all12, rules == 12) and np.array_equal(omit, count == 27)
            and np.array_equal(diagnoses[:, 6:], np.column_stack((
                all12 & iso, spare & iso, all12 & omit, spare & omit, all12 & iso & omit, spare & iso & omit)))
            and np.array_equal(np.flatnonzero(full), full_take),
            'P31 compound diagnoses')
    near = count >= 26
    for key, want in zip(('retain26', 'all12_26', 'spare_26', 'spare_iso_26'),
                         (near, all12 & near, spare & near, spare_iso & near), strict=True):
        require(np.array_equal(raw[want], interval_points(segments, size, PANEL.index(key))),
                'P31 near omission ' + key)
    totals['failed_omit'] = np.zeros((n, 27), np.int32)
    np.add.at(totals['failed_omit'], raw_line, ~retained)
    for key, value, width in (('rules', rules, 13), ('retained', count, 28)):
        totals[key] = np.bincount(raw_line.astype(np.int64) * width + value,
                                  minlength=n * width).reshape(n, width)
    for key, values in totals.items():
        require(archive[key].dtype == np.uint16 and np.array_equal(archive[key], values),
                'P31 auxiliary summary ' + key)


def verify_joint_projection(archive, axis, native_masks):
    """Join native control masks at the union of their projected run starts."""
    joint = axis['joint']
    size = len(joint)
    projected = {}
    for d, (starts, values) in native_masks.items():
        rows, local = np.divmod(starts, len(axis[d]))
        mapped = np.r_[0, np.searchsorted(joint, axis[d][:-1], side='right')]
        projected[d] = (rows * size + mapped[local], values)
    at = np.unique(np.concatenate([step for step, _ in projected.values()]))
    masks = {d: values[np.searchsorted(step, at, side='right') - 1][None, :, :]
             for d, (step, values) in projected.items()}
    packed = [t.p.pack(masks[d], d)[:, 0, :].T for d in DS]
    combined = packed[0] & packed[1] & packed[2]
    raw = masks[K][0, :, 0].copy()
    for d in PRODUCTS:
        raw &= masks[d][0, :, 0] & masks[d][0, :, 3]
    values = np.column_stack((combined, raw))
    change = np.r_[True, (at[1:] % size == 0) | np.any(values[1:] != values[:-1], axis=1)]
    require(np.array_equal(archive['joint_first'], at[change])
            and np.array_equal(archive['joint_values'], values[change]), 'P31 native joint projection')


def native_readouts(archive, hashes, axis, native, n, line, state):
    out, native_masks = {}, {}
    for d in DS:
        size = len(axis[d])
        starts, values = archive[d + '_first'], archive[d + '_values']
        verify_encoding(starts, values, n, size, np.uint32, 2 if d == K else 5)
        require((values <= t.ev.FULL).all(), 'P31 native control width ' + d)
        verify_fingerprint(hashes, d + '_first', starts)
        verify_fingerprint(hashes, d + '_values', values)
        native_masks[d] = (starts, values)

        step, alarms = archive[d + '_step'], archive[d + '_alarms']
        length = verify_encoding(step, alarms, n, size, np.int16, len(COUNTS))
        require((alarms >= 0).all(), 'P31 native count range ' + d)
        dense = np.repeat(alarms, length, axis=0).reshape(n, size, len(COUNTS))
        verify_fingerprint(hashes, d + '_counts', dense)
        check_descriptor(hashes[d + '_rank'], np.float64, (n, size, len(RANKS)), d + '_rank')

        at, grid = native[d][state], native[d][axis['fixed']]
        counts, rank, fixed = (archive[d + '_' + key] for key in ('counts', 'rank', 'fixed'))
        require(counts.dtype == np.int16 and np.array_equal(counts, dense[line, at])
                and rank.dtype == np.float64 and rank.shape == (len(line), len(RANKS))
                and fixed.dtype == np.float64
                and fixed.shape == (n, len(grid), len(COUNTS) + len(RANKS))
                and np.array_equal(fixed[..., :len(COUNTS)], dense[:, grid])
                and np.isfinite(rank).all() and np.isfinite(fixed).all(), 'P31 native readout ' + d)
        repeated = (line[1:] == line[:-1]) & (at[1:] == at[:-1])
        require(np.array_equal(rank[1:][repeated], rank[:-1][repeated]), 'P31 aliased native rank ' + d)
        for j, x in enumerate(grid):
            hits = at == x
            require(np.array_equal(rank[hits], fixed[line[hits], j, len(COUNTS):]),
                    'P31 fixed rank projection ' + d)
        repeated = grid[1:] == grid[:-1]
        require(np.array_equal(fixed[:, 1:][:, repeated], fixed[:, :-1][:, repeated]),
                'P31 aliased fixed values ' + d)
        out.update({d + '_counts': counts, d + '_rank': rank, d + '_fixed': fixed})
    verify_joint_projection(archive, axis, native_masks)
    return out


def read_piece(archive, axis, native, entry, first, stop):
    require(set(archive.files) == set(ARCHIVE_FIELDS), 'P31 shard fields')
    data = {key: archive[key] for key in ARCHIVE_FIELDS}
    n, size = stop - first, len(axis['joint'])
    hashes = entry['hashes']
    counts, runs, segments, fixed = (data[key] for key in ('counts', 'runs', 'segments', 'fixed'))
    verify_segments(segments, counts, runs, fixed, axis, n, entry['stats'])

    raw_line, raw_state = data['raw_line'], data['raw_state']
    raw = interval_points(segments, size, RAW)
    require(raw_line.dtype == raw_state.dtype == np.uint16 and raw_line.shape == raw_state.shape == raw.shape
            and np.array_equal(raw, raw_line.astype(np.int64) * size + raw_state), 'P31 raw coordinates')
    for key, val in (('line', raw_line), ('state', raw_state)):
        verify_fingerprint(hashes, key, val)

    line, state = data['line'], data['state']
    full = interval_points(segments, size, FULL)
    take = np.searchsorted(raw, full)
    require(np.all(take < len(raw)) and np.array_equal(raw[take], full)
            and line.dtype == state.dtype == np.uint16 and np.array_equal(line, raw_line[take])
            and np.array_equal(state, raw_state[take]), 'P31 complete coordinates')
    verify_diagnostics(data, segments, counts, hashes, n, size, raw, raw_line, take)

    cuts = segments[segments[:, 1] == FULL]
    lengths = cuts[:, 3].astype(np.int64) - cuts[:, 2] + 1
    out = dict(counts=counts, runs=runs, fixed=fixed, line=line + first, state=state,
               first=np.repeat(cuts[:, 2], lengths), last=np.repeat(cuts[:, 3], lengths))
    require(np.all((out['first'] <= state) & (state <= out['last'])), 'P31 complete interval bounds')
    out.update(native_readouts(data, hashes, axis, native, n, line, state))

    for d in PRODUCTS:
        val = data[d + '_minimum']
        require(val.dtype == np.float64 and val.shape == (len(full), len(MINIMUM))
                and not data[d + '_missed'][take].any()
                and np.isfinite(val).all() and t.pr.rs.ok(val).all()
                and np.array_equal(val[:, :2], np.rint(val[:, :2])), 'P31 omission minima ' + d)
        out[d + '_minimum'] = val
    v, m = (out[d + '_minimum'] for d in PRODUCTS)
    drop_fp = (v[:, 1] >= 1) & (m[:, 1] >= 1)
    drop_both = drop_fp & (v[:, 0] >= 2) & (m[:, 0] >= 2)
    for key, expected in (('drop_fp', drop_fp), ('drop_both', drop_both)):
        require(data[key].dtype == np.bool_ and np.array_equal(data[key], expected)
                and np.array_equal(full[expected], interval_points(segments, size, PANEL.index(key))),
                'P31 omission segment ' + key)
        out[key] = expected
    segments[:, 0] += first
    out['segments'] = segments
    out.update({key: data[key] for key in WIDE_KEYS})
    return out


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
            'P31 signal totals ' + name)
    out = dict(joint=axis['joint'], thresholds=axis['thresholds'], fixed_state=axis['fixed'],
               **{key: axis[key] for key in (*SPLIT_FIELDS, *MASK_FIELDS)})
    out.update({key: np.concatenate([part[key] for part in shards]) for key in PIECE_FIELDS})
    out.update(point_axes(axis, out['state']))
    size = len(axis['joint'])
    packed = out['line'].astype(np.int64) * size + out['state']
    require(set(out) == set(FIELDS) and len(packed) == totals['spare_iso_omit']
            and np.all(packed[1:] > packed[:-1]) and out['counts'].shape == (len(ACTIONS), len(PANEL)),
            'P31 extraction field coverage and order ' + name)
    # Unreconstructable fingerprints remain available under these signed shard receipts.
    origin = dict(receipt=proof, axis=rec['axis'], pieces=rec['pieces'],
                  risk_scores=t.digest([t.sha(axis[key].tobytes()) for key in SPLIT_FIELDS]),
                  concentration=rec['spec']['bits'])
    return {key: out[key] for key in FIELDS}, origin, rec['stats']


def read(name, receipt, fields=None):
    """Read an authenticated axis. Point arrays are ordered by global line, then state."""
    return read_axis(DEST, name, receipt, fields)


def read_axis(directory, name, receipt, fields):
    record = receipt['grid'][name]
    saved, _ = signed_json(directory / (name + '.json'), record['receipt'])
    require(saved['name'] == name and saved['design'] == t.digest(receipt['design'])
            and all(saved[key] == record[key] for key in ROW_FIELDS),
            'P31 extracted signal receipt ' + name)
    path = directory / (name + '.npz')
    match_file(path, record['sha256'], record['bytes'])
    with np.load(path, allow_pickle=False) as archive:
        require(tuple(archive.files) == FIELDS, 'P31 extracted fields ' + name)
        keys = FIELDS if fields is None else (fields,) if isinstance(fields, str) else fields
        return {key: archive[key] for key in keys}


def verify_factorization(grid):
    """The P31 risk score depends on MS, and the CP mask depends on its own cut only."""
    risks, cuts = {}, {}
    for name, (risk, code, rule, threshold) in zip(NAMES, t.SETTINGS, strict=True):
        origin = grid[name]['source']
        score_hash = origin['risk_scores']
        cut_hash = origin['concentration']
        require(risks.setdefault(risk, score_hash) == score_hash
                and cuts.setdefault((code, rule, threshold), cut_hash) == cut_hash,
                'P31 risk/CP factorization ' + name)


def check():
    """Return (extraction directory, manifest) bound to the current full P31 receipt."""
    _, design, accepted, parent, _ = authenticate(True)
    receipt, _ = signed_json(DEST / 'accepted.json')
    grid = receipt['grid']
    require(receipt['design'] == design and receipt['source'] == parent
            and set(grid) == set(NAMES) and receipt['stats'] == accepted['stats']
            and all(grid[name]['source']['receipt'] == accepted['signals'][name] for name in NAMES)
            and sum(row['states'] for row in grid.values()) == accepted['stats']['spare_iso_omit'],
            'P31 extraction directory receipt')
    verify_factorization(grid)
    return DEST, receipt


def publish(destination, name, arrays, origin, design_hash, verify):
    path = destination / (name + '.npz')
    proof = t.p.compress(path, arrays, verify)
    row = dict(source=origin, sha256=proof, bytes=path.stat().st_size,
               states=len(arrays['line']), segments=len(arrays['segments']))
    manifest = path.with_suffix('.json')
    t.s.rs.fixed(manifest, dict(**row, name=name, design=design_hash), verify)
    return dict(**row, receipt=hashfile(manifest))


def worker(name):
    source, design_hash, verify = OWNER
    start = time.monotonic()
    arrays, origin, stats = build(source, name)
    if not verify:
        require(shutil.disk_usage(ROOT).free > 10 * 2**30 and time.time() < upstream.END, 'disk or time')
    row = publish(DEST, name, arrays, origin, design_hash, verify)
    return name, row, stats, round(time.monotonic() - start, 2)


def smoke_extract(source, names):
    """Round-trip signed axes through disposable NPZs, including deterministic byte verification."""
    design = source[1]
    with TemporaryDirectory(prefix='p31-extract-', dir='/tmp') as folder:
        scratch = Path(folder)
        for name in names:
            start = time.monotonic()
            arrays, origin, stats = build(source, name)
            path = scratch / f'{name}.npz'
            np.savez_compressed(path, **arrays)
            expected = io.BytesIO()
            np.savez_compressed(expected, **arrays)
            match_file(path, t.sha(expected.getbuffer()))
            row = dict(source=origin, sha256=hashfile(path), bytes=path.stat().st_size,
                       states=len(arrays['line']), segments=len(arrays['segments']))
            manifest = path.with_suffix('.json')
            manifest.write_text(json.dumps(dict(**row, name=name, design=t.digest(design))), encoding='utf-8')
            receipt = dict(design=design, grid={name: dict(**row, receipt=hashfile(manifest))})
            loaded = read_axis(scratch, name, receipt, None)
            require(all(np.array_equal(loaded[key], arrays[key]) for key in FIELDS), 'P31 smoke read')
            print('smoke passed', name, len(origin['pieces']), row['segments'],
                  {key: stats[key] for key in ('states', 'raw', 'spare_iso_omit', 'drop_fp', 'drop_both')},
                  round(time.monotonic() - start, 2), flush=True)


def run(workers, verify, smoke):
    global OWNER
    t.install()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'P31 CPU extraction')
    source = authenticate(smoke is None)
    if smoke is not None:
        smoke_extract(source, smoke)
        return

    if not verify:
        DEST.mkdir(exist_ok=True, parents=True)
    _, design, accepted, parent, _ = source
    with (DEST / 'run.lock').open('r' if verify else 'a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        OWNER = source, t.digest(design), verify
        grid = {}
        totals = Counter()
        try:
            with mp.get_context('fork').Pool(min(workers, len(NAMES))) as pool:
                for i, (name, row, stats, seconds) in enumerate(pool.imap_unordered(worker, NAMES), 1):
                    require(name not in grid, 'P31 duplicate extraction ' + name)
                    grid[name] = row
                    totals.update(stats)
                    if i <= 10 or i % 25 == 0 or i == len(NAMES):
                        print('extracted', i, len(NAMES), name, row['states'], row['bytes'], seconds, flush=True)
        finally:
            OWNER = None
        require(set(grid) == set(NAMES) and dict(totals) == accepted['stats']
                and hashfile(source[0] / 'accepted.json') == parent, 'P31 aggregate extraction coverage')
        verify_factorization(grid)
        t.s.rs.fixed(DEST / 'accepted.json', dict(design=design, source=parent, grid=grid,
                                                 stats=dict(totals)), verify)
        print('accepted', verify, parent, dict(totals), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true', help='rebuild and compare published NPZ bytes')
    mode.add_argument('--smoke', nargs='*', metavar='RGNNNN', help='verify individually signed axes in /tmp')
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error('--workers must be between 1 and 32')
    smoke = (args.smoke or EARLY) if args.smoke is not None else None
    if smoke is not None and (len(set(smoke)) != len(smoke) or any(name not in INDEX for name in smoke)):
        parser.error('provide unique P31 signal names from RG0001 through RG0672')
    run(args.workers, args.verify, smoke)

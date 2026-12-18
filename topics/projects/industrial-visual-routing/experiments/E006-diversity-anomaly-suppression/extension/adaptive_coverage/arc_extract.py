"""Authenticate P32 axes and extract P31-compatible intersections and fixed readouts."""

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
from types import FunctionType

import numpy as np

import arc_data as t
import arc_run as upstream
import rg_extract as replay
from arc_data import ACTIONS, CHUNKS, DS, HERE, K, M, NAMES, PANEL, ROOT, V, hashfile, require
from rg_extract import (
    ARCHIVE_FIELDS, AXIS_FIELDS, COUNTS, FIELDS, FINGERPRINT_ONLY, FULL, MASK_FIELDS,
    MINIMUM, NATIVE_HASHES, PIECE_FIELDS, PRODUCTS, RANKS, RAW, ROW_FIELDS, SPLIT_FIELDS,
    STAT_FIELDS, WIDE_KEYS, contains, fingerprint, fixed_bitmap, interval_points, match_file,
    piece_receipt, point_axes, publish, read_axis, read_piece, signed_json, verify_encoding,
    verify_fingerprint, verify_joint_projection, verify_segments,
)

DEST = ROOT / 'extract'
INDEX = {name: i for i, name in enumerate(NAMES)}
KEYS = {str(first) for first, _ in CHUNKS}
EARLY = ('AC0001', 'AC0002', 'AC0005')
OWNER = None


def authenticate(full):
    stamp = upstream.check()
    base = t.run_dir(t.TAG)
    accepted = parent = specs = None
    if full:
        accepted, parent = signed_json(base / 'accepted.json')
        require(accepted['stamp'] == stamp and accepted['run'] == base.name
                and set(accepted['signals']) == set(NAMES)
                and set(accepted['stats']) == STAT_FIELDS, 'P32 aggregate receipt')
        table = accepted['table']
        match_file(t.OUT / 'signals.csv', table['sha256'], table['bytes'])
        rows = t.csv_rows(t.OUT / 'signals.csv')
        require(tuple(row['name'] for row in rows) == NAMES and table['rows'] == len(NAMES),
                'P32 signed signal table')
        specs = {row['name']: row for row in rows}

    inputs, inputs_hash = signed_json(base / 'inputs.json', accepted['inputs'] if full else None)
    config, config_hash = signed_json(base / 'config.json', inputs['config'])
    require(inputs['stamp'] == stamp and inputs['run'] == config['run'] == base.name
            and config['tag'] == t.TAG and config['authorization'] == t.AUTH
            and config['parents'] == [t.run_dir(tag).name for tag in upstream.PARENTS]
            and config['scope'] == dict(stamp=stamp, directions=len(ACTIONS), signals=len(NAMES)),
            'P32 signed input scope')
    tables = inputs['tables']
    require(set(tables) == {'directions', 'quantiles'}, 'P32 signed input tables')
    for key, rows in (('directions', t.labels()), ('quantiles', t.GRID)):
        path = t.OUT / (key + '.csv')
        rec = tables[key]
        match_file(path, rec['sha256'], rec['bytes'])
        require(t.checked_csv(path, rows, True) == rec, 'P32 signed ' + key)

    lengths = {}
    for phase, d in t.SPLITS:
        categories, rows = t.cohort(d, phase)
        require(t.keyset(rows) == inputs['datasets'][d][phase]
                and sorted(categories) == inputs['datasets'][d]['cats'],
                f'P32 {phase} {d} sample order')
        lengths[f'{phase}-{d}'] = len(rows)
    require((len(NAMES), len(ACTIONS), len(PANEL), len(t.LEVELS), len(t.GRID), sum(lengths.values()))
            == (912, 800, 21, 11, 228, 16399), 'P32 planned coverage')

    scripts = {name: hashfile(HERE / name) for name in (
        'arc_extract.py', 'test_arc_extract.py', '../risk_crossing/rg_extract.py',
        '../risk_blend/rb_extract.py',
    )}
    design = dict(run=base.name, stamp=stamp, inputs=inputs_hash, config=config_hash,
                  scripts=scripts, tables=tables, panels=list(PANEL), controls=list(t.REF),
                  datasets=list(DS), image_counts=lengths, fields=list(FIELDS), counts=list(COUNTS),
                  rank=list(RANKS), minimum=list(MINIMUM), fixed_levels=list(t.LEVELS),
                  segments=['line', 'panel', 'first', 'last'], ranges='closed state indexes',
                  intervals='left-open, right-closed for the risk threshold',
                  fingerprint_only=list(FINGERPRINT_ONLY))
    return base, design, accepted, parent, specs


_verify_axes = t.bound(replay.verify_axes, t=t, ACTIONS=ACTIONS)


def verify_axes(axis, spec, lengths):
    native = _verify_axes(axis, spec, lengths)
    if spec['rule'] == 'endpoint':
        target = {0.: sum(lengths.values()), 2.: 0}
        require(spec['threshold'] in target and spec['concentrated'] == target[spec['threshold']],
                'P32 constant concentration endpoint')
    return native


_signal_source = t.bound(replay.signal_source, t=t, INDEX=INDEX, KEYS=KEYS, verify_axes=verify_axes)


def signal_source(source, name):
    folder, rec, proof, axis, native = _signal_source(source, name)
    require(len(axis['joint']) == 16400, 'P32 continuous risk axis ' + name)
    return folder, rec, proof, axis, native


build = t.bound(replay.build, t=t, ACTIONS=ACTIONS, CHUNKS=CHUNKS, signal_source=signal_source)


def read(name, receipt, fields=None):
    """Read an authenticated axis. Point arrays are ordered by global line, then state."""
    return read_axis(DEST, name, receipt, fields)


def verify_factorization(grid):
    """Reuse each MS score vector and each (CP, numeric threshold) mask across the grid."""
    risks, cuts = {}, {}
    for name, row in grid.items():
        risk, code, _, threshold = t.SETTINGS[INDEX[name]]
        origin = row['source']
        score_hash, cut_hash = origin['risk_scores'], origin['concentration']
        require(risks.setdefault(risk, score_hash) == score_hash
                and cuts.setdefault((code, threshold), cut_hash) == cut_hash,
                'P32 risk/CP factorization ' + name)


def check():
    """Return (extraction directory, manifest) bound to the current full P32 receipt."""
    _, design, accepted, parent, _ = authenticate(True)
    receipt, _ = signed_json(DEST / 'accepted.json')
    grid = receipt['grid']
    require(receipt['design'] == design and receipt['source'] == parent
            and set(grid) == set(NAMES) and receipt['stats'] == accepted['stats']
            and all(grid[name]['source']['receipt'] == accepted['signals'][name] for name in NAMES)
            and sum(row['states'] for row in grid.values()) == accepted['stats']['spare_iso_omit'],
            'P32 extraction directory receipt')
    verify_factorization(grid)
    return DEST, receipt


def smoke_extract(source, names):
    """Rebuild individually signed axes and check deterministic NPZ bytes in /tmp."""
    design = source[1]
    receipt = dict(design=design, grid={})
    with TemporaryDirectory(prefix='p32-extract-', dir='/tmp') as folder:
        scratch = Path(folder)
        for name in names:
            start = time.monotonic()
            arrays, origin, stats = build(source, name)
            path = scratch / (name + '.npz')
            np.savez_compressed(path, **arrays)
            expected = io.BytesIO()
            np.savez_compressed(expected, **arrays)
            match_file(path, t.sha(expected.getbuffer()))
            row = dict(source=origin, sha256=hashfile(path), bytes=path.stat().st_size,
                       states=len(arrays['line']), segments=len(arrays['segments']))
            manifest = path.with_suffix('.json')
            manifest.write_text(json.dumps(dict(**row, name=name, design=t.digest(design))), encoding='utf-8')
            receipt['grid'][name] = dict(**row, receipt=hashfile(manifest))
            loaded = read_axis(scratch, name, receipt, None)
            require(all(np.array_equal(loaded[key], arrays[key]) for key in FIELDS), 'P32 smoke read')
            print('smoke passed', name, len(origin['pieces']), row['segments'],
                  {key: stats[key] for key in ('states', 'raw', 'spare_iso_omit', 'drop_fp', 'drop_both')},
                  row['sha256'], round(time.monotonic() - start, 2), flush=True)
    verify_factorization(receipt['grid'])
    print('smoke factorization passed', *names, flush=True)


# The fork pool resolves worker in this module. The run globals and mutable owner are P32's.
worker = FunctionType(replay.worker.__code__, globals(), 'worker')
run = FunctionType(replay.run.__code__, globals(), 'run')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true', help='rebuild and compare published NPZ bytes')
    mode.add_argument('--smoke', nargs='*', metavar='ACNNNN', help='verify individually signed axes in /tmp')
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error('--workers must be between 1 and 32')
    smoke = (args.smoke or EARLY) if args.smoke is not None else None
    if smoke is not None and (len(set(smoke)) != len(smoke) or any(name not in INDEX for name in smoke)):
        parser.error('provide unique P32 signal names from AC0001 through AC0912')
    run(args.workers, args.verify, smoke)

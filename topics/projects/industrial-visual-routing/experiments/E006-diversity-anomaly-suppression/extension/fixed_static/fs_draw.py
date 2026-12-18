"""P46 fixed-static comparisons on the historical P35 and P43 paired draws."""

from argparse import ArgumentParser
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

import fs_data as data

STATIC = data.STATIC
COLUMNS = (*STATIC, 'all24', 'own_static')
ALL24, OWN = 6, 7
REPS, BYTES = 2000, 250
SCHEMA = 1
CHUNK = 512
POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)


def count(packed):
    """Count passing draws in each big-endian bitmap."""
    return POPCOUNT[packed].sum(axis=-1, dtype=np.uint16)


def intersections(packed, observed, statics=(), *, with24=True, own_static=False):
    """Return the selected intersection bitmap, draw count and original outcome."""
    static_columns = tuple(STATIC.index(name) for name in statics)
    columns = static_columns + ((ALL24,) if with24 else ()) + ((OWN,) if own_static else ())
    result = np.full((*packed.shape[:-2], BYTES), 255, np.uint8)
    point = np.ones(observed.shape[:-1], bool)
    for col in columns:
        result &= packed[..., col, :]
        point &= observed[..., col]
    return result, count(result), point


@dataclass
class Draws:
    receipt: dict
    positions: dict
    packed: np.ndarray
    observed: np.ndarray
    counts: np.ndarray
    columns = COLUMNS

    def intersection(self, statics=(), *, with24=True, own_static=False, rows=slice(None)):
        if isinstance(statics, str):
            statics = (statics,)
        return intersections(self.packed[rows], self.observed[rows], statics,
                             with24=with24, own_static=own_static)


def design(study, dataset):
    from authority import AUTH

    source = data.stage(study)
    data.require(tuple(source.index.DS) == data.DATASETS and source.draw.REPS == REPS,
                 'fixed-static draw specification')
    return dict(schema=SCHEMA, study=study, dataset=dataset, draws=REPS, bitorder='big',
                columns=list(COLUMNS), position_fields=list(data.position_fields(study)),
                roles=list(data.ROLES), paths=source.paths, positions=source.labels,
                seed=source.draw.SEED, references=list(source.index.REF), authorization=AUTH,
                numpy=np.__version__, chunk=CHUNK,
                comparison=dict(VisA='micro >, false positives <=, macro AUROC delta >= -1e-14',
                                MVTec='micro >, false positives <=, macro AUROC delta >= -1e-14',
                                KSDD2='AP >'),
                code={name: source.hashfile(data.HERE / name) for name in ('fs_data.py', 'fs_draw.py')},
                inputs=data.parent_receipts(study, dataset))


def read(source, dataset, *, verify=True, position_fields=None):
    """Open verified output mmaps and the unchanged, signed position arrays."""
    stage = data.stage(source)
    folder = data.root(source) / source / dataset
    mark = stage.load(folder / 'accepted.json')
    data.require(mark['spec'] == design(source, dataset), 'fixed-static receipt input or code drift')
    data.require(mark['paths'] == stage.paths and mark['positions'] == stage.labels
                 and mark['files'].keys() == {'packed', 'observed', 'counts'}, 'fixed-static receipt layout')
    arrays = (stage.draw.reopen(folder, mark['files']) if verify else
              {k: np.load(folder / (k + '.npy'), allow_pickle=False, mmap_mode='r')
               for k in mark['files']})
    validate_layout(arrays, stage.paths)
    _, positions = data.load_positions(source, position_fields)
    return Draws(mark, positions, **arrays)


def validate_layout(arrays, paths):
    prefix = (paths, len(COLUMNS))
    for key, shape, dtype in (('packed', (*prefix, BYTES), np.uint8),
                              ('observed', prefix, bool), ('counts', prefix, np.uint16)):
        value = arrays[key]
        data.require(value.shape == shape and value.dtype == dtype, f'fixed-static {key} layout')


def make_arrays(folder, paths):
    shape = (paths, len(COLUMNS))
    return {key: np.lib.format.open_memmap(folder / (key + '.npy'), mode='w+', shape=size, dtype=dtype)
            for key, size, dtype in (('packed', (*shape, BYTES), np.uint8),
                                      ('observed', shape, bool), ('counts', shape, np.uint16))}


def joint_bits(pool, targets, compare):
    """Compare pooled values against every target using draw zero only for the original."""
    shape = (pool[0].shape[0], len(targets))
    packed = np.empty((*shape, BYTES), np.uint8)
    observed = np.empty(shape, bool)
    for i, target in enumerate(targets):
        flags = compare(pool, target)
        data.require(flags.shape == (shape[0], REPS + 1), 'bootstrap draw axis')
        packed[:, i] = np.packbits(flags[:, 1:], axis=1, bitorder='big')
        observed[:, i] = flags[:, 0]
    return packed, observed


def select_own(packed, observed, columns):
    rows = np.arange(len(columns))[:, None]
    return packed[rows, columns], observed[rows, columns]


def check_positions(source, p):
    slot, owner, loc = p['slot'], p['owner'], p['loc']
    data.require(loc.shape == (source.labels, 7)
                 and p['cuts'].shape == (source.labels, 2)
                 and p['rates'].shape == (source.labels, len(data.DATASETS))
                 and len(slot) == source.labels and len(owner) == source.paths
                 and np.all(slot < source.paths) and np.all(owner < source.labels)
                 and np.array_equal(slot[owner], np.arange(source.paths))
                 and np.array_equal(loc[:, 4], p['line'][slot])
                 and np.array_equal(p['rates'][owner][slot], p['rates']),
                 'historical parameter-position to path map')


def check_block(primary, positions, summary, dataset, history, paths, offsets, packed, observed, panel):
    """Check all historical gates and original decisions at every output path."""
    source = primary.source
    role_ids = [source.index.LABELS.index(name) for name in data.ROLES]
    ds = data.DATASETS.index(dataset)
    own = data.own_columns(source, positions['line'][paths])
    own_bits, own_points = select_own(packed, observed, own)
    all24 = packed[:, ALL24]
    original24 = observed[:, ALL24]
    points = primary.points
    expect_over = history['over'][offsets[:, None], role_ids]
    expect_original = points['against'][paths[:, None], role_ids] > 0
    data.require(np.array_equal(all24, history['vs24'][offsets, 0])
                 and np.array_equal(own_bits, expect_over)
                 and np.array_equal(original24, points['against24'][paths, 0])
                 and np.array_equal(own_points, expect_original), 'historical W and own-static decisions')
    own_and24 = all24 & np.bitwise_and.reduce(own_bits, axis=1)
    constant = list(source.summary.GATES).index('constant')
    data.require(np.array_equal(count(all24), positions['rates'][positions['owner'][paths], ds])
                 and np.array_equal(count(all24), summary['counts'][paths, 0, ds, 0])
                 and np.array_equal(count(own_and24), summary['sets'][paths, constant, ds])
                 and np.array_equal(original24 & own_points.all(1),
                                    summary['point_sets'][paths, constant, ds]),
                 'historical W and own-static summary')
    point_columns = (8,) if dataset == 'KSDD2' else (0, 1, 7)
    observed_metrics = tuple(points['observed'][paths, 0][:, point_columns].T)
    public_points = np.column_stack([source.draw.compare(observed_metrics, panel[name][1])
                                    for name in STATIC])
    data.require(np.array_equal(observed[:, :ALL24], public_points),
                 'draw zero and signed original comparison agree')
    return np.bitwise_and.reduce(own_bits, axis=1), own_points.all(1)


def write_blocks(primary, panel, positions, dataset, arrays, selected):
    source = primary.source
    outcomes = data.OutcomeTiles(source, dataset)
    _, summary = source.summary.read(('counts', 'sets', 'point_sets'))
    data.require(tuple(source.summary.GATES['constant']) ==
                 tuple(source.index.LABELS.index(k) for k in data.ROLES), 'historical own-static gate')
    slots = outcomes.slots[selected]
    targets = [panel[name][0] for name in STATIC]
    targets.append(source.draw.extrema(primary.controls, np.arange(24)))
    groups = list(source.index.pp.groups(slots // outcomes.block))
    w_index = source.index.LABELS.index('W')
    for done, (tile, rows) in enumerate(groups, 1):
        first = tile * outcomes.block
        historic = outcomes.read(first)
        for start in range(0, len(rows), CHUNK):
            dest = rows[start:start + CHUNK]
            paths = selected[dest]
            unique, back = np.unique(slots[dest], return_inverse=True)
            representatives = outcomes.owners[unique]
            codes, inverse = np.unique(primary.path_codes[:, representatives, w_index].T,
                                       axis=0, return_inverse=True)
            mapper = inverse[back]
            data.require(np.array_equal(codes[mapper].T, primary.path_codes[:, paths, w_index]),
                         'historical W score grouping')
            packed, observed = joint_bits(primary.pool(codes.T), targets, source.draw.compare)
            packed, observed = packed[mapper], observed[mapper]
            own_bits, own_point = check_block(primary, positions, summary, dataset, historic,
                                               paths, slots[dest] - first, packed, observed, panel)
            arrays['packed'][dest, :OWN] = packed
            arrays['packed'][dest, OWN] = own_bits
            arrays['observed'][dest, :OWN] = observed
            arrays['observed'][dest, OWN] = own_point
            arrays['counts'][dest, :OWN] = count(packed)
            arrays['counts'][dest, OWN] = count(own_bits)
        if done == 1 or done % 20 == 0 or done == len(groups):
            print('historical tiles', source.study, dataset, done, len(groups), flush=True)


def run(study, dataset, *, verify=False, smoke=False):
    started = time.monotonic()
    params = design(study, dataset)
    source = data.stage(study)
    dest = data.root(study) / study / dataset
    _, position = data.load_positions(study)
    check_positions(source, position)
    primary = data.load_bootstrap(source, dataset, position)
    donor = None
    if study == 'P35':
        _, donor_position = data.load_positions('P43', ('line',))
        donor = data.load_bootstrap(data.stage('P43'), dataset, donor_position)
    static = data.panel(primary, donor)
    selected = np.arange(source.paths)
    if smoke:
        selected = np.sort(np.concatenate([
            ids[np.linspace(0, len(ids) - 1, min(3, len(ids)), dtype=int)]
            for line in np.unique(position['line'])
            for ids in (np.flatnonzero(position['line'] == line),)]))
    with TemporaryDirectory(dir=data.scratch(study), prefix=f'{study}-{dataset}-') as temp:
        staged = Path(temp) / 'result'
        staged.mkdir()
        arrays = make_arrays(staged, len(selected))
        write_blocks(primary, static, position, dataset, arrays, selected)
        for array in arrays.values():
            array.flush()
        files = {key: source.hashfile(staged / (key + '.npy')) for key in arrays}
        data.require(design(study, dataset) == params, 'fixed-static source changed during evaluation')
        mark = dict(spec=params, files=files, paths=len(selected),
                    positions=source.labels if not smoke else None,
                    static={name: item[2] for name, item in static.items()})
        if smoke:
            reopened = source.draw.reopen(staged, files)
            validate_layout(reopened, len(selected))
            data.require(np.array_equal(reopened['counts'], count(reopened['packed'])), 'smoke bitmap counts')
            print('selected paths', selected.tolist(), 'counts', arrays['counts'].tolist(), flush=True)
        elif verify:
            data.require(source.load(dest / 'accepted.json') == mark, 'fixed-static receipt differs from replay')
            source.draw.reopen(dest, files)
        else:
            from common6 import put

            for key in files:
                (staged / (key + '.npy')).chmod(0o400)
            put(staged / 'accepted.json', mark, pretty=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            data.require(not dest.exists(), 'fixed-static result already exists, use --verify')
            os.rename(staged, dest)
    print('fixed-static', study, dataset, len(selected), 'verify', verify,
          'smoke', smoke, 'seconds', round(time.monotonic() - started, 2), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=tuple(data.STUDIES))
    parser.add_argument('dataset', choices=data.DATASETS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    data.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'fixed-static requires CPU-only runtime')
    data.scratch(args.study).mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = data.scratch(args.study) / f'{args.study}-{args.dataset}.lock'
    with lock.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.smoke:
            dest = data.root(args.study) / args.study / args.dataset / 'accepted.json'
            data.require(dest.exists() == args.verify, 'use --verify exactly for an existing result')
        run(args.study, args.dataset, verify=args.verify, smoke=args.smoke)


if __name__ == '__main__':
    main()

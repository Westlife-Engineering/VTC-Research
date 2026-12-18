"""Aggregate P46's 64 common-static subsets over the signed P35/P43 draws."""

from argparse import ArgumentParser
import csv
from dataclasses import dataclass
import fcntl
from itertools import chain, combinations
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

import fs_data as data
import fs_draw as draw

STATIC = draw.STATIC
DATASETS = data.DATASETS
BITS = 1 << np.arange(len(STATIC), dtype=np.uint8)
SUBSETS = 1 << len(STATIC)
FULL = SUBSETS - 1
MAJORITY = draw.REPS // 2
BACKGROUNDS = {2: 'RGD341', 6: 'RGD093', 7: 'RGD095'}
MATCHED = (2, 6)
CHUNK = 512
SCHEMA = 1
TABLES = ('subsets', 'steps', 'overlap', 'recovery', 'pair_changes', 'full_pass')


def subset_mask(names):
    """Encode a subset with STATIC[0] as the least significant bit."""
    if isinstance(names, str):
        names = (names,)
    value = 0
    for name in names:
        value |= int(BITS[STATIC.index(name)])
    return value


def subset_names(mask):
    data.require(0 <= mask <= FULL, 'public static subset range')
    return tuple(name for bit, name in zip(BITS, STATIC, strict=True) if mask & int(bit))


def masks_for_points(observed):
    return (observed[:, :draw.ALL24] * BITS).sum(axis=1, dtype=np.uint8)


def subset_intersections(packed, observed):
    """Return per-row counts and original decisions for all subsets after column all24."""
    data.require(packed.ndim == 3 and packed.shape[1:] == (draw.ALL24 + 1, draw.BYTES)
                 and observed.shape == packed.shape[:2], 'subset draw block layout')
    n = len(packed)
    patterns = np.zeros((n, draw.REPS), np.uint8)
    for col, bit in enumerate(BITS):
        flags = np.unpackbits(packed[:, col], axis=1, bitorder='big')
        patterns |= flags * bit
    qualified = np.unpackbits(packed[:, draw.ALL24], axis=1, bitorder='big').astype(bool)
    # Each row has its own 64-bin histogram of exact passing patterns.
    row_bins = np.arange(n, dtype=np.intp)[:, None] * SUBSETS
    counts = np.bincount((row_bins + patterns)[qualified], minlength=n * SUBSETS)
    counts = counts.reshape(n, SUBSETS).astype(np.uint16)
    # Add all supersets to each subset, one bit at a time.
    for step in map(int, BITS):
        pairs = counts.reshape(n, SUBSETS // (2 * step), 2, step)
        pairs[:, :, 0] += pairs[:, :, 1]
    masks = np.arange(SUBSETS, dtype=np.uint8)
    points = masks_for_points(observed)[:, None]
    return counts, observed[:, draw.ALL24, None] & ((points & masks) == masks)


def match_routes(lines, bitmaps):
    """Pair the two 3×3 backgrounds on both full, byte-identical routing bitmaps."""
    data.require(lines.ndim == 1 and len(bitmaps) == len(lines)
                 and bitmaps.ndim == 3 and bitmaps.shape[1] == 2 and bitmaps.dtype == np.uint8
                 and np.isin(lines, tuple(BACKGROUNDS)).all(), 'routing bitmap layout')
    lookup = {}
    for left in np.flatnonzero(lines == MATCHED[0]):
        key = bitmaps[left].tobytes()
        data.require(key not in lookup, 'duplicate routing bitmap within RGD341')
        lookup[key] = left
    right_keys = set()
    matched = []
    for right in np.flatnonzero(lines == MATCHED[1]):
        key = bitmaps[right].tobytes()
        data.require(key not in right_keys, 'duplicate routing bitmap within RGD093')
        right_keys.add(key)
        if key in lookup:
            matched.append((lookup[key], right))
    return np.asarray(sorted(matched), dtype=np.int32).reshape(-1, 2)


def layouts(n, m):
    subset_shape = (n, SUBSETS, len(DATASETS))
    singles_shape = (n, len(STATIC), len(DATASETS))
    return dict(counts=(subset_shape, np.uint16), observed=(subset_shape, bool),
                single_counts=(singles_shape, np.uint16), single_observed=(singles_shape, bool),
                own_mask=((n,), np.uint8), score=((n,), np.int32), strong=((n,), bool),
                pairs=((m, 2), np.int32), pair_index=((n,), np.int32),
                pair_counts=((m, SUBSETS, len(DATASETS)), np.uint16),
                pair_own_counts=((m, len(DATASETS)), np.uint16))


def output(study):
    return data.root(study) / study / 'subsets'


def design(study):
    source = data.stage(study)
    root = data.root(study) / study
    from authority import AUTH

    files = {'positions': data.position_receipt(source),
             'historical_summary': source.summary.ROWS / 'accepted.json',
             **{d: root / d / 'accepted.json' for d in DATASETS}}
    return dict(schema=SCHEMA, study=study, paths=source.paths, positions=source.labels,
                datasets=list(DATASETS), static=list(STATIC), draws=draw.REPS,
                strict_cut=MAJORITY, authorization=AUTH,
                background={str(k): dict(label=v, own=list(source.index.TRIPLES[k]))
                            for k, v in BACKGROUNDS.items() if k != 7 or study == 'P43'},
                matched_background=list(MATCHED), numpy=np.__version__,
                code={name: source.hashfile(data.HERE / name)
                      for name in ('fs_data.py', 'fs_draw.py', 'fs_subsets.py', 'PLAN.md')},
                inputs={k: dict(path=str(path.relative_to(source.root)), sha256=source.hashfile(path))
                        for k, path in files.items()})


@dataclass
class SubsetResult:
    study: str
    receipt: dict
    arrays: dict

    def positions(self, fields=None):
        return data.load_positions(self.study, fields)[1]

    def draws(self, dataset, *, verify=True):
        return draw.read(self.study, dataset, verify=verify, position_fields=('line',))

    def own(self, rows=slice(None)):
        """Return own-static joint counts and original decisions, conditioned on all24."""
        selected = np.arange(len(self.arrays['own_mask']))[rows]
        masks = self.arrays['own_mask'][selected]
        return self.arrays['counts'][selected, masks], self.arrays['observed'][selected, masks]

    def table(self, name):
        if name not in TABLES:
            raise KeyError(name)
        return output(self.study) / (name + '.csv')


def read(study, fields=None, *, verify=True):
    """Read the current signed output and optionally select the read-only NPY fields."""
    source = data.stage(study)
    folder = output(study)
    receipt = source.load(folder / 'accepted.json')
    data.require(receipt['spec'] == design(study), 'subset receipt source or code drift')
    data.require((receipt['paths'], receipt['positions']) == (source.paths, source.labels),
                 'subset receipt population')
    n, m = receipt['paths'], receipt['pairs']
    layout = layouts(n, m)
    data.require(0 <= m <= n // 2 and receipt['files'].keys() == layout.keys()
                 and receipt['tables'].keys() == set(TABLES), 'subset receipt file layout')
    selected = {key: receipt['files'][key] for key in (layout if fields is None else fields)}
    arrays = open_arrays(source, folder, selected, layout, verify=verify)
    if verify:
        check_tables(source, folder, receipt['tables'])
    return SubsetResult(study, receipt, arrays)


def open_arrays(source, folder, files, layout, *, verify):
    values = (source.draw.reopen(folder, files) if verify else
              {key: np.load(folder / (key + '.npy'), mmap_mode='r', allow_pickle=False)
               for key in files})
    for key, value in values.items():
        shape, dtype = layout[key]
        data.require(value.shape == shape and value.dtype == dtype, f'subset {key} layout')
    return values


def check_tables(source, folder, files):
    for name, proof in files.items():
        data.require(source.hashfile(folder / (name + '.csv')) == proof, f'subset CSV digest {name}')


def blocks(size):
    for first in range(0, size, CHUNK):
        yield slice(first, min(first + CHUNK, size))


def check_draws(packed, observed, incoming, counts, points, own_masks, history):
    """Recheck raw columns, own-static and key subset columns directly from packed draws."""
    data.require(np.array_equal(draw.count(packed), incoming), 'raw bitmap column counts')
    lookups = [0, *map(int, BITS), FULL, *(FULL ^ int(bit) for bit in BITS)]
    for mask in lookups:
        _, direct, original = draw.intersections(packed, observed, subset_names(mask))
        data.require(np.array_equal(counts[:, mask], direct)
                     and np.array_equal(points[:, mask], original), f'direct intersection {mask}')
    rows = np.arange(len(counts))
    selection = np.nonzero(own_masks[:, None] & BITS[None, :])[1].reshape(len(rows), len(data.ROLES))
    own_bitmap = np.bitwise_and.reduce(packed[rows[:, None], selection], axis=1)
    own_original = observed[rows[:, None], selection].all(axis=1)
    data.require(np.array_equal(own_bitmap, packed[:, draw.OWN])
                 and np.array_equal(own_original, observed[:, draw.OWN]), 'historical own-static bitmaps')
    rate, previous24, previous_own, previous_point = history
    data.require(np.array_equal(counts[:, 0], rate)
                 and np.array_equal(counts[:, 0], previous24)
                 and np.array_equal(counts[rows, own_masks], previous_own)
                 and np.array_equal(points[rows, own_masks], previous_point),
                 'signed 24 and own-static intersections')
    for step in map(int, BITS):
        # The layout splits the subset axis at the current bit.
        sibling = counts.reshape(len(rows), SUBSETS // (2 * step), 2, step)
        point_sibling = points.reshape(len(rows), SUBSETS // (2 * step), 2, step)
        data.require(np.all(sibling[:, :, 0] >= sibling[:, :, 1])
                     and np.all(point_sibling[:, :, 0] >= point_sibling[:, :, 1]),
                     'subset monotonicity')


def aggregate(study, arrays, selected, position, historical):
    source = data.stage(study)
    constant = list(source.summary.GATES).index('constant')
    owners = position['owner'][selected]
    for axis, dataset in enumerate(DATASETS):
        dataset_draw = draw.read(study, dataset, position_fields=('line',))
        data.require(np.array_equal(position['line'], dataset_draw.positions['line']),
                     f'{dataset} signed route order')
        for part in blocks(len(selected)):
            rows = selected[part]
            packed, observed = dataset_draw.packed[rows], dataset_draw.observed[rows]
            incoming = dataset_draw.counts[rows]
            counts, points = subset_intersections(packed[:, :draw.OWN], observed[:, :draw.OWN])
            check_draws(packed, observed, incoming, counts, points, arrays['own_mask'][part],
                        (position['rates'][owners[part], axis], historical['counts'][rows, 0, axis, 0],
                         historical['sets'][rows, constant, axis], historical['point_sets'][rows, constant, axis]))
            arrays['counts'][part, :, axis], arrays['observed'][part, :, axis] = counts, points
            arrays['single_counts'][part, :, axis] = incoming[:, :draw.ALL24]
            arrays['single_observed'][part, :, axis] = observed[:, :draw.ALL24]
        for part in blocks(len(arrays['pairs'])):
            left, right = arrays['pairs'][part].T
            lrows, rrows = selected[left], selected[right]
            lp, rp = dataset_draw.packed[lrows], dataset_draw.packed[rrows]
            intersection = lp & rp
            points = dataset_draw.observed[lrows] & dataset_draw.observed[rrows]
            counts, originals = subset_intersections(intersection[:, :draw.OWN], points[:, :draw.OWN])
            own = draw.count(intersection[:, draw.ALL24] & intersection[:, draw.OWN])
            both = arrays['counts']
            l_own = both[left, arrays['own_mask'][left], axis]
            r_own = both[right, arrays['own_mask'][right], axis]
            data.require(np.array_equal(originals, arrays['observed'][left, :, axis]
                                        & arrays['observed'][right, :, axis])
                         and np.all(counts <= np.minimum(both[left, :, axis], both[right, :, axis]))
                         and np.all(own <= np.minimum(l_own, r_own))
                         and np.all(counts[:, FULL] <= own)
                         and np.all(counts[:, FULL] == draw.count(np.bitwise_and.reduce(
                             intersection[:, :draw.OWN], axis=1))), 'matched-route intersection')
            arrays['pair_counts'][part, :, axis] = counts
            arrays['pair_own_counts'][part, axis] = own
        print('aggregated', study, dataset, len(selected), 'pairs', len(arrays['pairs']), flush=True)


@dataclass
class Population:
    sample: str
    rows: np.ndarray
    positions: np.ndarray


def populations(source, position, selected, lines, paired):
    slot = position['slot']
    total_positions = np.bincount(slot, minlength=len(position['line']))[selected]
    rows = np.arange(len(selected))
    yield Population('all', rows, total_positions)
    for tag, name in BACKGROUNDS.items():
        idx = rows[lines == tag]
        if len(idx):
            yield Population(name, idx, total_positions[idx])
        if tag in MATCHED:
            for kind, use in (('matched', paired[idx]), ('unmatched', ~paired[idx])):
                part = idx[use]
                if len(part):
                    yield Population(f'{name}_{kind}', part, total_positions[part])
    for j, name in enumerate(source.positions.STUDIES):
        use = position['loc'][:, 0] == j
        weight = np.bincount(slot[use], minlength=len(position['line']))[selected]
        idx = rows[weight > 0]
        if len(idx):
            yield Population(name, idx, weight[idx])


def statistics(values):
    return dict(low=int(values.min()), median=float(np.median(values)),
                mean=float(values.mean()), high=int(values.max()))


def qualified(rows, use, arrays, weights):
    return dict(routes=int(use.sum()), positions=int(weights[use].sum()),
                scores=len(np.unique(arrays['score'][rows[use]])))


def subset_rows(arrays, population):
    rows, weights = population.rows, population.positions
    strong = arrays['strong'][rows]
    paired = arrays['pair_index'][rows] >= 0
    for mask in range(SUBSETS):
        c = arrays['counts'][rows, mask]
        p = arrays['observed'][rows, mask]
        weak = c.min(axis=1)
        strict = weak > MAJORITY
        original = p.all(axis=1)
        stats = dict(sample=population.sample, mask=mask, static='|'.join(subset_names(mask)),
                     routes=len(rows), positions=int(weights.sum()), paired_routes=int(paired.sum()),
                     unpaired_routes=int((~paired).sum()))
        stats.update({f'min_{key}': value for key, value in statistics(weak).items()})
        for axis, dataset in enumerate(DATASETS):
            stats.update({f'{dataset}_{key}': value for key, value in statistics(c[:, axis]).items()})
            stats[dataset + '_strict'] = int((c[:, axis] > MAJORITY).sum())
            stats[dataset + '_original'] = int(p[:, axis].sum())
        for name, use in (('strict', strict), ('original', original), ('complete', strict & original),
                          ('strict_strong', strict & strong), ('complete_strong', strict & original & strong)):
            stats.update({f'{name}_{key}': value for key, value in qualified(rows, use, arrays, weights).items()})
        yield stats


def four_way(prefix, before, after):
    return {prefix + 'both': int((before & after).sum()),
            prefix + 'before_only': int((before & ~after).sum()),
            prefix + 'after_only': int((~before & after).sum()),
            prefix + 'neither': int((~before & ~after).sum())}


def transition(before, after, original_before, original_after, overlap):
    """Describe gate changes at identical draws, with a separate cross-library minimum."""
    for axis, dataset in enumerate((*DATASETS, 'min')):
        minimum = axis == len(DATASETS)
        start, end = (before.min(axis=1), after.min(axis=1)) if minimum else (before[:, axis], after[:, axis])
        start_point, end_point = ((original_before.all(axis=1), original_after.all(axis=1)) if minimum
                                  else (original_before[:, axis], original_after[:, axis]))
        change = end.astype(np.int32) - start
        stats = dict(dataset=dataset, routes=len(start), lower=int((change < 0).sum()),
                     same=int((change == 0).sum()), higher=int((change > 0).sum()))
        stats.update({f'delta_{k}': v for k, v in statistics(change).items()})
        stats.update(four_way('majority_', start > MAJORITY, end > MAJORITY))
        stats.update(four_way('original_', start_point, end_point))
        if minimum:
            # There is no single draw bitmap for the minimum of three library counts.
            stats.update(dict(draw_both='', draw_before_only='', draw_after_only='', draw_neither='',
                              routes_with_draw_before_only='', routes_with_draw_after_only=''))
        else:
            both = overlap[:, axis].astype(np.int32)
            before_only, after_only = start - both, end - both
            neither = draw.REPS - both - before_only - after_only
            data.require(np.all(before_only >= 0) and np.all(after_only >= 0)
                         and np.all(neither >= 0), 'same-draw transition accounting')
            stats.update(dict(draw_both=int(both.sum()), draw_before_only=int(before_only.sum()),
                              draw_after_only=int(after_only.sum()), draw_neither=int(neither.sum()),
                              routes_with_draw_before_only=int((before_only > 0).sum()),
                              routes_with_draw_after_only=int((after_only > 0).sum())))
        yield stats


def step_gate_rows(arrays, population, own_steps):
    rows = population.rows
    zero = np.zeros(len(rows), np.uint8)
    public_masks = [zero + (1 << i) - 1 for i in range(1, len(STATIC) + 1)]
    own_masks = [own_steps[rows, i] for i in range(len(data.ROLES))]
    counts, points = arrays['counts'], arrays['observed']
    paths = [('own', [zero, *own_masks], data.ROLES), ('public', [zero, *public_masks], STATIC),
             ('own_to_public', [own_masks[-1], public_masks[-1]], ('all_six',))]
    for chain, masks, names in paths:
        for before_mask, after_mask, added in zip(masks[:-1], masks[1:], names, strict=True):
            start, end = counts[rows, before_mask], counts[rows, after_mask]
            for rec in transition(start, end, points[rows, before_mask], points[rows, after_mask], end):
                yield dict(sample=population.sample, chain=chain, step=added, **rec)


def recovery_rows(arrays, population):
    rows = population.rows
    counts, points = arrays['counts'], arrays['observed']
    full = counts[rows, FULL]
    for omitted, bit in zip(STATIC, BITS, strict=True):
        mask = FULL ^ int(bit)
        for rec in transition(full, counts[rows, mask], points[rows, FULL], points[rows, mask], full):
            yield dict(sample=population.sample, omit=omitted, mask=mask, **rec)


def overlap_rows(arrays, population):
    """Pairwise failure overlap among draws already passing 24, within each library."""
    rows = population.rows
    counts = arrays['counts'][rows]
    baseline = counts[:, 0].astype(np.int32)
    for left, right in combinations(range(len(STATIC)), 2):
        lbit, rbit = map(int, BITS[[left, right]])
        both_pass = counts[:, lbit | rbit]
        left_only = counts[:, rbit] - both_pass
        right_only = counts[:, lbit] - both_pass
        both_fail = baseline - counts[:, lbit] - counts[:, rbit] + both_pass
        data.require(np.all(both_fail >= 0) and np.array_equal(baseline, both_pass.astype(np.int32)
                     + left_only + right_only + both_fail), 'static failure overlap accounting')
        for axis, dataset in enumerate(DATASETS):
            yield dict(sample=population.sample, dataset=dataset, left=STATIC[left], right=STATIC[right],
                       routes=len(rows), draws_all24=int(baseline[:, axis].sum()),
                       both_pass=int(both_pass[:, axis].sum()), left_only_fails=int(left_only[:, axis].sum()),
                       right_only_fails=int(right_only[:, axis].sum()), both_fail=int(both_fail[:, axis].sum()))


def pair_rows(arrays):
    pairs = arrays['pairs']
    if not len(pairs):
        return
    left, right = pairs.T
    counts, points = arrays['counts'], arrays['observed']
    for mask in range(SUBSETS):
        for rec in transition(counts[left, mask], counts[right, mask], points[left, mask],
                              points[right, mask], arrays['pair_counts'][:, mask]):
            yield dict(before='RGD341', after='RGD093', gate='common', mask=mask,
                       static='|'.join(subset_names(mask)), **rec)
    l_own, r_own = arrays['own_mask'][pairs].T
    for rec in transition(counts[left, l_own], counts[right, r_own], points[left, l_own],
                          points[right, r_own], arrays['pair_own_counts']):
        yield dict(before='RGD341', after='RGD093', gate='own', mask='', static='', **rec)


def full_pass_rows(arrays, selected, position):
    counts = arrays['counts']
    points = arrays['observed']
    for row in np.flatnonzero(counts[:, FULL].min(axis=1) > MAJORITY):
        route = selected[row]
        owner = position['owner'][route]
        loc = position['loc'][owner]
        own = arrays['own_mask'][row]
        record = dict(route=int(route), owner=int(owner), source_group=int(loc[0]), source_row=int(loc[1]),
                      risk=int(loc[2]), concentration=int(loc[3]), background=BACKGROUNDS[int(loc[4])],
                      t=float(position['cuts'][owner, 0]), cp=float(position['cuts'][owner, 1]),
                      score=int(arrays['score'][row]), strong=int(arrays['strong'][row]),
                      pair=int(arrays['pair_index'][row]), own_mask=int(own))
        for mask, prefix in ((0, 'all24'), (own, 'own'), (FULL, 'public')):
            record.update({prefix + '_' + d: int(counts[row, mask, axis]) for axis, d in enumerate(DATASETS)})
            record[prefix + '_original'] = int(points[row, mask].all())
        yield record


TRANSITION_FIELDS = ('dataset', 'routes', 'lower', 'same', 'higher', 'delta_low', 'delta_median',
                     'delta_mean', 'delta_high', 'majority_both', 'majority_before_only',
                     'majority_after_only', 'majority_neither', 'original_both',
                     'original_before_only', 'original_after_only', 'original_neither', 'draw_both',
                     'draw_before_only', 'draw_after_only', 'draw_neither',
                     'routes_with_draw_before_only', 'routes_with_draw_after_only')
PASS_FIELDS = ('route', 'owner', 'source_group', 'source_row', 'risk', 'concentration',
               'background', 't', 'cp', 'score', 'strong', 'pair', 'own_mask',
               *(f'{gate}_{field}' for gate in ('all24', 'own', 'public')
                 for field in (*DATASETS, 'original')))


def write_csv(folder, name, records, hashfile, fields=None):
    if fields is None:
        first = next(records)
        fields = tuple(first)
        records = chain((first,), records)
    path = folder / (name + '.csv')
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    return hashfile(path)


def write_tables(source, folder, arrays, selected, position, lines, own_steps):
    groups = list(populations(source, position, selected, lines, arrays['pair_index'] >= 0))
    hashfile = source.hashfile
    return dict(
        subsets=write_csv(folder, 'subsets',
                          (row for group in groups for row in subset_rows(arrays, group)), hashfile),
        steps=write_csv(folder, 'steps',
                        (row for group in groups for row in step_gate_rows(arrays, group, own_steps)), hashfile),
        overlap=write_csv(folder, 'overlap',
                          (row for group in groups for row in overlap_rows(arrays, group)), hashfile),
        recovery=write_csv(folder, 'recovery',
                           (row for group in groups for row in recovery_rows(arrays, group)), hashfile),
        pair_changes=write_csv(folder, 'pair_changes', pair_rows(arrays), hashfile,
                               ('before', 'after', 'gate', 'mask', 'static', *TRANSITION_FIELDS)),
        full_pass=write_csv(folder, 'full_pass', full_pass_rows(arrays, selected, position), hashfile, PASS_FIELDS),
    )


def smoke_rows(lines):
    parts = [np.flatnonzero(lines == k) for k in np.unique(lines)]
    return np.sort(np.concatenate([v[np.linspace(0, len(v) - 1, min(4, len(v)), dtype=int)] for v in parts]))


def build(study, folder, *, smoke):
    source = data.stage(study)
    mark, position = data.load_positions(study, (*data.POSITION, 'mask'))
    draw.check_positions(source, position)
    data.require(mark['spec']['order'] == [list(split) for split in source.positions.ORDER]
                 and tuple(source.positions.ORDER) == tuple((p, d) for d in DATASETS for p in ('cal', 'test')),
                 'calibration and test bitmap segment order')
    _, historical = source.summary.read(('counts', 'sets', 'point_sets', 'scores'))
    selected = smoke_rows(position['line']) if smoke else np.arange(source.paths)
    owners = position['owner'][selected]
    lines = position['line'][selected]
    data.require(np.all(position['rates'][owners] > MAJORITY)
                 and np.array_equal(position['loc'][:, 5:7], position['loc'][position['owner'], 5:7][position['slot']]),
                 '24-majority population and historical single-delete flags')
    bitmaps = position['mask'][selected] if smoke else position['mask']
    pairs = match_routes(lines, bitmaps)
    data.require(np.array_equal(bitmaps[pairs[:, 0]], bitmaps[pairs[:, 1]]), 'exact paired routing bitmaps')
    own_steps = np.bitwise_or.accumulate(BITS[data.own_columns(source, lines)], axis=1)
    layout = layouts(len(selected), len(pairs))
    arrays = {key: np.lib.format.open_memmap(folder / (key + '.npy'), mode='w+', dtype=dtype, shape=shape)
              for key, (shape, dtype) in layout.items()}
    arrays['own_mask'][:] = own_steps[:, -1]
    arrays['strong'][:] = position['loc'][owners, 6] > 0
    arrays['score'][:] = historical['scores'][selected, 0]
    arrays['pairs'][:] = pairs
    arrays['pair_index'][:] = -1
    arrays['pair_index'][pairs] = np.arange(len(pairs), dtype=np.int32)[:, None]
    aggregate(study, arrays, selected, position, historical)
    tables = write_tables(source, folder, arrays, selected, position, lines, own_steps)
    for array in arrays.values():
        array.flush()
    files = {key: source.hashfile(folder / (key + '.npy')) for key in layout}
    return dict(paths=len(selected), positions=source.labels if not smoke else None,
                pairs=len(pairs), files=files, tables=tables)


def run(study, *, verify=False, smoke=False):
    from common6 import put

    start = time.monotonic()
    source = data.stage(study)
    dest = output(study)
    spec = design(study)
    scratch = data.scratch(study)
    with TemporaryDirectory(dir=scratch, prefix=f'subsets-{study}-') as temp:
        staged = Path(temp) / 'result'
        staged.mkdir()
        mark = dict(spec=spec, **build(study, staged, smoke=smoke))
        data.require(design(study) == spec, 'subset sources changed during evaluation')
        if verify:
            data.require(source.load(dest / 'accepted.json') == mark, 'subset receipt differs from replay')
        if verify or smoke:
            folder = dest if verify else staged
            open_arrays(source, folder, mark['files'], layouts(mark['paths'], mark['pairs']), verify=True)
            check_tables(source, folder, mark['tables'])
        else:
            put(staged / 'accepted.json', mark, pretty=True)
            for path in staged.iterdir():
                path.chmod(0o400)
            data.require(not dest.exists(), 'subset result already exists, use --verify')
            os.rename(staged, dest)
    print('subsets', study, mark['paths'], 'pairs', mark['pairs'], 'verify', verify,
          'smoke', smoke, 'seconds', round(time.monotonic() - start, 2), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=tuple(data.STUDIES))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    data.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'subsets require the CPU-only runtime')
    scratch = data.scratch(args.study)
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (scratch / f'subsets-{args.study}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.smoke:
            data.require((output(args.study) / 'accepted.json').exists() == args.verify,
                         'use --verify exactly for an existing subset result')
        run(args.study, verify=args.verify, smoke=args.smoke)


if __name__ == '__main__':
    main()

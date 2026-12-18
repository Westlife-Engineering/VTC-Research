"""Reproduce the P30 scan census and exact three-library routing comparisons."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

import rb_data as t
import rb_extract as ex
from common6 import encode

PANEL = ex.PANEL
FULL = ex.FULL
DROP_FP, DROP_BOTH = (PANEL.index(key) for key in ('drop_fp', 'drop_both'))
FOCUS = ('raw', 'all12', 'host21', 'spare_iso_omit', 'drop_fp', 'drop_both')
INTERVAL_RULES = (FULL, DROP_FP, DROP_BOTH)
BIT = np.uint32(1) << np.arange(len(PANEL), dtype=np.uint32)
PUBLIC = t.OUT / 'panorama'
SOURCES = ('rb_tables.py', 'test_rb_tables.py', 'rb_extract.py', 'rb_run.py',
           'rb_data.py', 'rb_compact.py', 'PLAN.md', '../../runtime.sh')
SPLITS = ex.SPLIT_FIELDS
READOUT = tuple(f'{d}_{k}' for d in t.DS for k in (*ex.COUNTS, *ex.RANKS))
COUNT_FIELDS = np.array([READOUT.index(f'{d}_{k}') for d in t.DS for k in ex.COUNTS])
RANK_FIELDS = np.array([READOUT.index(f'{d}_{k}') for d in t.DS for k in ex.RANKS])
MARGINS = (*(f'{d}_{k}' for d in (t.V, t.M)
             for k in ('micro_margin', 'fp_margin', 'auc_margin', 'worst_micro_margin',
                       'worst_fp_margin', 'worst_auc_margin', 'micro05_margin')),
           'KSDD2_ap_margin', 'KSDD2_worst_ap_margin')
OMISSIONS = tuple(f'{d}_omit_{k}' for d in (t.V, t.M) for k in ex.MINIMUM)
FIELDS = ('joint', 'thresholds', 'fixed_state', 'counts', 'runs', 'segments', 'fixed',
          'line', 'state', 'drop_fp', 'drop_both', *SPLITS,
          *(f'{d}_{key}' for d in t.DS for key in ('counts', 'rank', 'fixed')),
          t.V + '_min', t.M + '_min')
COMPARISONS = ('same_z_direct', 'same_z_swapped', 'any_z_direct', 'any_z_swapped',
               'cstar_direct', 'cstar_swapped', 'raw_c_direct', 'raw_c_swapped')
PARTITION = ('direct_z', 'swapped_z_only', 'direct_c_only', 'swapped_c_only', 'new_assignment')
OWNER = None


@dataclass
class CutAxis:
    """A threshold state is the unique admissible prefix of its size."""

    order: np.ndarray
    rank: np.ndarray
    upper: np.ndarray
    by_size: np.ndarray

    @classmethod
    def from_scores(cls, score, joint):
        order = np.argsort(-score, kind='stable')
        rank = np.empty(len(score), np.int32)
        rank[order] = np.arange(len(score), dtype=np.int32)
        boundaries = np.r_[0, np.flatnonzero(score[order][1:] != score[order][:-1]) + 1, len(score)]
        upper = boundaries[::-1].copy()
        ex.require(len(upper) == len(joint) and np.array_equal(score[order[upper[:-1] - 1]], joint[:-1])
                   and np.isposinf(joint[-1]), 'P30 all-image tie block coverage')
        by_size = np.full(len(score) + 1, -1, np.int32)
        by_size[upper] = np.arange(len(upper), dtype=np.int32)
        return cls(order, rank, upper, by_size)


@dataclass
class Anchor:
    axis: CutAxis
    points: dict | None
    raw_key: np.ndarray | None


def point_keys(line, state, size):
    return line.astype(np.int64) * size + state


def readouts(axis, suffix):
    if suffix == 'fixed':
        return np.concatenate([axis[d + '_fixed'] for d in t.DS], axis=-1)
    return np.concatenate([array for d in t.DS
                           for array in (axis[d + '_counts'], axis[d + '_rank'])], axis=-1)


def anchor(axis, points=None):
    model = CutAxis.from_scores(np.concatenate([axis[key] for key in SPLITS]), axis['joint'])
    packed = None if points is None else point_keys(points['line'], points['state'], len(axis['joint']))
    return Anchor(model, points, packed)


def matching_states(target, source, swapped=False):
    """Compare exact memberships, including ties and complement with exchanged endpoints."""
    n = len(target.order)
    ex.require(n == len(source.order), 'P30 aligned comparison image count')
    rank = source.rank[target.order]
    lookup_size = n - target.upper if swapped else target.upper
    base_state = source.by_size[lookup_size]
    if swapped:
        rank = n - 1 - rank
    # A prefix of k distinct ranks equals {0, ..., k-1} iff its maximum is k-1.
    # A complete baseline tie block is also required, enforced by by_size.
    maximum = np.r_[-1, np.maximum.accumulate(rank)]
    return np.where(maximum[target.upper] == target.upper - 1, base_state, -1)


def comparison(target, risk, anchors):
    size = len(target.upper)
    sources = np.full((len(COMPARISONS), size), -1, np.int16)
    matches = np.full((len(COMPARISONS), size), -1, np.int32)
    for j, alternative in anchors.items():
        kind, z, _, _ = t.SIGNALS[j]
        direct = {'risk': 2, 'concentration': 4, 'raw': 6}[kind]
        for shift in (0, 1):
            states = matching_states(target, alternative.axis, swapped=bool(shift))
            groups = (shift, direct + shift) if kind == 'risk' and z == risk else (direct + shift,)
            for key in groups:
                take = (states >= 0) & (sources[key] < 0)
                sources[key, take] = j
                matches[key, take] = states[take]
    take = sources >= 0
    category = np.select((take[2], take[3], take[4] | take[6], take[5] | take[7]),
                         (0, 1, 2, 3), default=4)
    return sources, matches, category


def fixed_rules(bitmap):
    return (bitmap[..., None] & BIT) != 0


def direction_groups(roster):
    n = len(roster)
    result = {('all', 'all'): np.arange(n)}
    split = defaultdict(list)
    for i, row in enumerate(roster):
        values = [('single', row['changes'])] if int(row['single']) else [('multiple', 'all')]
        if int(row['single']):
            values.append(('single', 'all'))
            if row['changes'] == 'activation':
                low, high = (t.hf.g.COORD[row[k]][3] == 'off' for k in ('low', 'high'))
                ex.require(low != high, 'P30 suppression activation direction')
                values.append(('activation', 'on' if low else 'off'))
        if int(row['P26']) or int(row['P26_reverse']):
            values.append(('P26', 'forward' if int(row['P26']) else 'reverse'))
        else:
            values.append(('P26', 'outside'))
        for key in values:
            split[key].append(i)
    result.update({group: np.array(idx) for group, idx in sorted(split.items())})
    return result


def axis_groups(kind, risk, code, alpha):
    result = [('all', 'all'), ('method', kind)]
    if risk:
        result.append(('risk_by_method', f'{kind}/{risk}'))
    if code:
        result.append(('concentration_by_method', f'{kind}/{code}'))
    if kind == 'blend':
        sign = '+' if alpha > 0 else '-'
        _, exponent = np.frexp(abs(alpha))
        exponent = int(exponent) - 1
        magnitude = 'below_one' if exponent < 0 else 'above_one' if exponent > 0 else 'one'
        result.extend([('sign', sign), ('signed_magnitude', f'{sign}/{magnitude}'),
                       ('alpha', f'{alpha:g}'), ('risk_cp_sign', f'{risk}/{code}/{sign}')])
    return result


def bounds(joint, first, last):
    return np.r_[-np.inf, joint][first], joint[last]


def interval_width(segments, shape, joint):
    line, panel, first, last = segments.T
    lower, upper = bounds(joint, first, last)
    width = np.zeros(shape, np.float64)
    finite = np.isfinite(lower) & np.isfinite(upper)
    np.maximum.at(width, (line[finite], panel[finite]), upper[finite] - lower[finite])
    return width


def intervals_with_fixed(segments, slots, shape, size):
    line, panel, first, last = segments.T
    available = np.r_[slots, size]
    hit = available[np.searchsorted(slots, first)] <= last
    present = np.zeros(shape, dtype=np.int32)
    np.add.at(present, (line[hit], panel[hit]), 1)
    return present


def cover_segments(segments, cells):
    """Count selected threshold states within each passing interval using a prefix sum."""
    prefix = np.vstack((np.zeros((1, cells.shape[1]), np.int64), np.cumsum(cells, axis=0)))
    return prefix[segments[:, 3].astype(np.int64) + 1] - prefix[segments[:, 2]]


def panel_lookup(segments, size, line, state):
    """Look up neighboring states without materializing direction by threshold arrays."""
    query = point_keys(line, state, size)
    found = np.zeros(len(query), np.uint32)
    for j, bit in enumerate(BIT):
        i, _, a, b = segments[segments[:, 1] == j].T
        begin, end = point_keys(i, a, size), point_keys(i, b, size)
        if len(begin):
            u = np.searchsorted(begin, query, side='right') - 1
            found[(state >= 0) & (state < size) & (u >= 0) & (query <= end[u])] |= bit
    return found


def split_counts(axis, states):
    at = axis['joint'][states]
    return np.stack([len(axis[key]) - np.searchsorted(np.sort(axis[key]), at) for key in SPLITS], axis=-1)


def static_controls():
    """Authenticate all original and resolution-shifted opponent readouts."""
    stamp = t.scan.check()
    refs = {d: dict(**t.p.controls(d), iso=t.ev.controls(d)['iso']) for d in t.DS}
    ex.require(all(ref['alarm'].shape == (3, 2, len(t.REF))
                   and ref['auc'].shape == ref['ap'].shape == (2, len(t.REF)) for ref in refs.values()),
               'P30 opponent and readout coverage')
    vals = {}
    rows = []
    for d, ref in refs.items():
        limits = dict(micro=ref['alarm'][:, 0].max(1), fp=ref['alarm'][:, 1].min(1),
                      auc=ref['auc'].max(1), ap=ref['ap'].max(1), iso=float(ref['iso'].max()))
        vals[d] = limits
        rows.extend(dict(dataset=d, metric=k, reading=j, value=v)
                    for k, a in limits.items() for j, v in enumerate(np.atleast_1d(a)))
    return vals, rows, dict(stamp=stamp, seal=t.hashfile(t.scan.LOCK), controls=list(t.REF))


def envelope(values, limits):
    """Readout margins against all 24 controls; positive changes favor the gate."""
    shape = values.shape[:-1]
    width = len(ex.COUNTS) + len(ex.RANKS)
    values = values.reshape(*shape, len(t.DS), width)
    margins = []
    for i, d in enumerate(t.DS):
        q = values[..., i, :]
        ref = limits[d]
        if d == t.K:
            ap = q[..., [8, 11]] - ref['ap']
            margins.extend((ap[..., 0], ap.min(-1)))
        else:
            micro = q[..., [0, 5, 3]] - ref['micro']
            fp = ref['fp'] - q[..., [1, 6, 4]]
            auc = q[..., [7, 10]] - ref['auc']
            margins.extend((micro[..., 0], fp[..., 0], auc[..., 0], micro.min(-1), fp.min(-1),
                            auc.min(-1), q[..., 9] - ref['iso']))
    return np.stack(margins, axis=-1)


def omission_readout(axis):
    return np.concatenate([axis[d + '_min'] for d in (t.V, t.M)], axis=-1)


def endpoints(anchors, sources, matches, axis, opposite):
    """Verify matched archived results on the same endpoints or their signed reverse."""
    line, state = axis['line'], axis['state']
    values = readouts(axis, 'point')
    omission = omission_readout(axis)
    number = 0
    for k in range(len(COMPARISONS)):
        active = sources[k, state]
        for j in np.unique(active[active >= 0]):
            other = anchors[j]
            if other.points is None:
                continue
            row = np.flatnonzero(active == j)
            same_line = opposite[line[row]] if k % 2 else line[row]
            index = point_keys(same_line, matches[k, state[row]], len(other.axis.upper))
            found = np.searchsorted(other.raw_key, index)
            ex.require(np.all(found < len(other.raw_key))
                       and np.array_equal(other.raw_key[found], index), 'P30 equivalent policies pass')
            rd = other.points['readout'][found]
            ex.require(np.array_equal(values[row][:, COUNT_FIELDS], rd[:, COUNT_FIELDS])
                       and np.allclose(values[row][:, RANK_FIELDS], rd[:, RANK_FIELDS], atol=t.TOL, rtol=0)
                       and np.allclose(omission[row], other.points['omission'][found], atol=t.TOL, rtol=0),
                       'P30 equivalent policy readouts')
            number += len(row)
    return number


def support_record(counts):
    return {f'{key}_U': int(n) for key, n in zip(SPLITS, counts, strict=True)}


def policy_keys(axis, model, roster):
    """Hash the selected bitmap; use one polarity for each action pair."""
    result = {}
    for i in np.unique(axis['state']):
        upper = np.zeros(len(model.order), bool)
        upper[model.order[:model.upper[i]]] = True
        key = np.packbits(upper, bitorder='little').tobytes()
        reverse = np.packbits(~upper, bitorder='little').tobytes()
        result[i] = key, reverse, t.sha(min(key, reverse))
    for line, state in zip(axis['line'], axis['state'], strict=True):
        lo, hi = (roster[line][k] for k in ('low', 'high'))
        key, reverse, partition = result[state]
        if lo > hi:
            lo, hi, key = hi, lo, reverse
        yield t.sha(encode([lo, hi]) + b'\0' + key), partition


def number(v):
    if np.isinf(v):
        return '-inf' if v < 0 else 'inf'
    return float(v)


def metadata(i):
    kind, risk, code, alpha = t.SIGNALS[i]
    exponent = int(np.frexp(abs(alpha))[1]) - 1 if alpha else ''
    return dict(signal=t.NAMES[i], method=kind, risk=risk, concentration=code, alpha=alpha,
                alpha_exponent=exponent, alpha_sign='+' if alpha > 0 else '-' if alpha < 0 else '')


def names(columns, row):
    return dict(zip(columns, row.tolist(), strict=True))


def interval_rows(meta, axis, roster, membership, category):
    joint, segments = axis['joint'], axis['segments']
    selected = segments[np.isin(segments[:, 1], INTERVAL_RULES)]
    line, panel, first, last = selected.astype(np.int32).T
    lo, hi = bounds(joint, first, last)
    positions = np.concatenate((first - 1, first, last, last + 1))
    all_lines = np.tile(line, 4)
    previous, inside_first, inside_last, following = panel_lookup(
        segments, len(joint), all_lines, positions).reshape(4, len(first))
    ex.require(not np.any(previous & BIT[panel]) and not np.any(following & BIT[panel]),
               'P30 maximal reported intervals')
    split = split_counts(axis, positions).reshape(4, len(first), len(SPLITS))
    lower_switch = split[0] - split[1]
    upper_switch = split[2] - split[3]
    ex.require((lower_switch.sum(1) > 0).all() and (upper_switch.sum(1) > 0).all(),
               'P30 interval edge changes an entire tie block')
    counts = cover_segments(selected, membership)
    part = cover_segments(selected, np.eye(len(PARTITION), dtype=bool)[category]) if category is not None else None
    for k, (i, rule, a, b) in enumerate(zip(line, panel, first, last, strict=True)):
        mask = (axis['fixed_state'] >= a) & (axis['fixed_state'] <= b)
        alpha = meta['alpha']
        scale = np.sqrt(1 + alpha * alpha)
        yield dict(signal=meta['signal'], arm=roster[i]['arm'], rule=PANEL[rule], first=int(a), last=int(b),
                   states=int(b - a + 1), left=number(lo[k]), right=number(hi[k]), width=number(hi[k] - lo[k]),
                   width_u=number((hi[k] - lo[k]) / scale) if meta['method'] != 'raw' else '',
                   before_t=number(joint[a - 1]), after_t=number(joint[b + 1]),
                   lost_before='+'.join(PANEL[j] for j in range(len(PANEL))
                                        if inside_first[k] & ~previous[k] & BIT[j]),
                   lost_after='+'.join(PANEL[j] for j in range(len(PANEL))
                                       if inside_last[k] & ~following[k] & BIT[j]),
                   **{f'lower_switch_{key}': int(n) for key, n in zip(SPLITS, lower_switch[k], strict=True)},
                   **{f'upper_switch_{key}': int(n) for key, n in zip(SPLITS, upper_switch[k], strict=True)},
                   fixed_positions='+'.join(f'{u:g}' for u in np.asarray(t.LEVELS)[:len(mask)][mask]),
                   **(names(COMPARISONS, counts[k]) if part is not None else dict.fromkeys(COMPARISONS, '')),
                   **(names(PARTITION, part[k]) if part is not None else dict.fromkeys(PARTITION, '')))


def point_rows(meta, axis, roster, model, margins, omission, sources, matches, category, splits):
    line, states = axis['line'], axis['state']
    lo, hi = bounds(axis['joint'], states, states)
    for k, (i, j, (policy, mask)) in enumerate(zip(line, states, policy_keys(axis, model, roster), strict=True)):
        witnesses = {}
        for c, key in enumerate(COMPARISONS):
            s = sources[c, j]
            seen = s >= 0
            witnesses[key + '_signal'] = t.NAMES[s] if seen else ''
            witnesses[key + '_state'] = int(matches[c, j]) if seen else ''
            if seen and c % 2:
                witnesses[key + '_arm'] = roster[int(roster[i]['opposite'])]['arm']
            else:
                witnesses[key + '_arm'] = roster[i]['arm'] if seen else ''
        yield dict(signal=meta['signal'], arm=roster[i]['arm'], line=int(i), state=int(j),
                   left=number(lo[k]), right=number(hi[k]), fixed_u='+'.join(
                       f'{u:g}' for u in np.asarray(t.LEVELS)[:len(axis['fixed_state'])][axis['fixed_state'] == j]),
                   drop_fp=int(axis['drop_fp'][k]), drop_both=int(axis['drop_both'][k]),
                   route_class=PARTITION[category[j]] if category is not None else '',
                   policy_sha256=policy, partition_sha256=mask, **support_record(splits[k]),
                   **names(MARGINS, margins[k]), **names(OMISSIONS, omission[k]), **witnesses)


def check_fixed_pair(anchors, risk, code, state):
    """Compare each blend and its pure counterpart at the same predeclared u and direction."""
    pure = {}
    for j, a in anchors.items():
        kind, z, cp, _ = t.SIGNALS[j]
        key = 'risk' if kind == 'risk' and z == risk else 'cstar' if kind == 'concentration' and cp == code else None
        if key is not None and a.points is not None:
            base = fixed_rules(a.points['fixed'])
            ex.require(base.shape == state.shape, 'P30 paired u and direction coverage')
            pure[key] = (base, state & ~base, base & ~state)
    return pure


def per_axis(name, axis, archive, anchors, roster, limits, scan_stats):
    i = ex.INDEX[name]
    meta = metadata(i)
    kind, risk, code, _ = t.SIGNALS[i]
    size = len(axis['joint'])
    n = len(roster)
    counts, runs, segments = (axis[k] for k in ('counts', 'runs', 'segments'))
    slots, cuts = axis['fixed_state'], axis['thresholds']
    levels = np.asarray(t.LEVELS)[:len(slots)]
    sums = names(PANEL, counts.sum(0))
    ex.verify_segments(segments, counts, runs, axis['fixed'], dict(joint=axis['joint'], fixed=slots),
                       n, dict(**sums, states=size * n))
    ex.require(scan_stats['states'] == size * n and all(scan_stats[k] == sums[k] for k in PANEL)
               and sums['spare_iso_omit'] == archive['states'] == len(axis['line'])
               and len(segments) == archive['segments'] and sums['drop_fp'] == axis['drop_fp'].sum()
               and sums['drop_both'] == axis['drop_both'].sum()
               and np.array_equal(slots, np.searchsorted(axis['joint'], cuts)), 'P30 extracted totals ' + name)
    model = CutAxis.from_scores(np.concatenate([axis[key] for key in SPLITS]), axis['joint'])
    source = np.full((len(COMPARISONS), size), -1, np.int16)
    match = np.full(source.shape, -1, np.int32)
    category = None
    checked = 0
    if kind == 'blend':
        source, match, category = comparison(model, risk, anchors)
        opposite = np.asarray([int(row['opposite']) for row in roster])
        checked = endpoints(anchors, source, match, axis, opposite)

    membership = source.T >= 0
    overlap = np.zeros((len(PANEL), len(COMPARISONS) + len(PARTITION)), np.int64)
    population = np.zeros(overlap.shape[1], np.int64)
    fixed_part = np.empty((len(slots), 0), bool)
    if category is not None:
        cells = np.column_stack((membership, np.eye(len(PARTITION), dtype=bool)[category]))
        passed = cover_segments(segments, cells)
        np.add.at(overlap, segments[:, 1], passed)
        population = cells.sum(0)
        fixed_part = cells[slots]
        ex.require(np.array_equal(overlap[:, -len(PARTITION):].sum(1), counts.sum(0))
                   and population[-len(PARTITION):].sum() == size,
                   'P30 joint route census')
    f = fixed_rules(axis['fixed'])
    fixed_margins = envelope(readouts(axis, 'fixed'), limits)
    fixed_pairs = check_fixed_pair(anchors, risk, code, f) if category is not None else {}
    point_margins = envelope(readouts(axis, 'point'), limits)
    omission = omission_readout(axis)
    by_split = split_counts(axis, np.arange(size))
    point_split = by_split[axis['state']]
    fixed_split = by_split[slots]
    split_sizes = np.array([len(axis[k]) for k in SPLITS]).reshape(2, len(t.DS)).sum(0)
    library = by_split[:, :len(t.DS)] + by_split[:, len(t.DS):]
    mixed = ((library > 0) & (library < split_sizes)).sum(1)
    support = np.eye(len(t.DS) + 1, dtype=bool)[mixed]
    support_pass = np.zeros((len(PANEL), support.shape[1]), np.int64)
    np.add.at(support_pass, segments[:, 1], cover_segments(segments, support))
    ex.require(np.array_equal(support_pass.sum(1), counts.sum(0)),
               'P30 library action support denominator')
    ex.require(np.array_equal(point_split.sum(1), model.upper[axis['state']])
               and np.array_equal(fixed_split.sum(1), model.upper[slots]), 'P30 per-split action census')
    wide = interval_width(segments, counts.shape, axis['joint'])
    fixed_intervals = intervals_with_fixed(segments, slots, counts.shape, size)
    ex.require(np.array_equal(fixed_intervals > 0, f.any(1)), 'P30 fixed thresholds within intervals')
    return dict(meta=meta, archive=archive, size=size, counts=counts, runs=runs, width=wide, fixed=f,
                fixed_intervals=fixed_intervals, scan_overlap=scan_stats['duplicates'],
                scan_matched=scan_stats['matches'],
                levels=levels, thresholds=cuts, fixed_states=slots, fixed_split=fixed_split,
                fixed_margins=fixed_margins, fixed_pairs=fixed_pairs, fixed_part=fixed_part,
                overlap=overlap, overlap_population=population, verified_witnesses=checked,
                library_support=support.sum(0), library_support_pass=support_pass,
                intervals=list(interval_rows(meta, axis, roster, membership, category)),
                points=list(point_rows(meta, axis, roster, model, point_margins, omission,
                                       source, match, category, point_split)))


class Population:
    def __init__(self, directions):
        self.directions = directions
        self.states = 0
        self.axes = 0
        self.active_axes = np.zeros(len(PANEL), np.int64)
        self.active_dir = np.zeros((directions, len(PANEL)), bool)
        self.stats = np.zeros((3, len(PANEL)), np.int64)
        self.width = np.zeros(len(PANEL))
        self.fixed_axes = 0
        self.unique_fixed_states = 0
        self.fixed_image_both = np.zeros(len(t.LEVELS), np.int64)
        self.fixed = np.zeros((len(t.LEVELS), len(PANEL)), np.int64)
        self.fixed_ever = np.zeros((2, len(PANEL)), np.int64)
        self.fixed_intervals = np.zeros((2, len(PANEL)), np.int64)
        self.fixed_margin = np.zeros((len(t.LEVELS), len(MARGINS)))
        self.fixed_coverage = np.zeros((len(t.LEVELS), len(SPLITS)), np.int64)
        self.paired_axes = Counter()
        self.paired = defaultdict(lambda: np.zeros((3, len(t.LEVELS), len(PANEL)), np.int64))
        self.route_denom = np.zeros(len(COMPARISONS) + len(PARTITION), np.int64)
        self.route = np.zeros((len(PANEL), len(self.route_denom)), np.int64)
        self.fixed_route = np.zeros((len(t.LEVELS), len(COMPARISONS) + len(PARTITION), len(PANEL)), np.int64)
        self.fixed_route_denom = np.zeros(self.fixed_route.shape[:2], np.int64)
        self.verified_witnesses = 0
        self.support = np.zeros(len(t.DS) + 1, np.int64)
        self.support_pass = np.zeros((len(PANEL), len(self.support)), np.int64)
        self.nominal_full_partitions = [set() for _ in range(len(PARTITION))]
        self.nominal_full_policies = [set() for _ in range(len(PARTITION))]

    def add(self, row, v, all_directions):
        self.axes += 1
        self.states += v['size'] * len(row)
        counts, runs = v['counts'][row], v['runs'][row]
        active = counts > 0
        self.active_axes += active.any(0)
        self.active_dir |= active
        self.stats += np.stack((counts.sum(0, dtype=np.int64), runs.sum(0, dtype=np.int64), active.sum(0)))
        self.width = np.maximum(self.width, v['width'][row].max(0))
        if len(v['levels']):
            self.fixed_axes += 1
            self.unique_fixed_states += len(np.unique(v['fixed_states']))
            f = v['fixed'][row].sum(0)
            self.fixed += f
            hit = v['fixed_intervals'][row]
            self.fixed_ever += np.stack((active.sum(0), (hit > 0).sum(0)))
            self.fixed_intervals += np.stack((runs.sum(0, dtype=np.int64), hit.sum(0)))
            self.fixed_margin += v['fixed_margins'][row].sum(0)
            self.fixed_coverage += v['fixed_split']
            support = v['fixed_split']
            three = support[:, :len(t.DS)] + support[:, len(t.DS):]
            self.fixed_image_both += ((three > 0) & (three < v['library_sizes'])).all(1)
            for key, p in v['fixed_pairs'].items():
                self.paired_axes[key] += 1
                self.paired[key] += np.stack([x[row].sum(0) for x in p])
            if v['meta']['method'] == 'blend':
                membership = v['fixed_part']
                self.fixed_route += membership[..., None] * f[:, None, :]
                self.fixed_route_denom += membership * len(row)
        if all_directions:
            self.support += v['library_support'] * len(row)
            self.support_pass += v['library_support_pass']
        if all_directions and v['meta']['method'] == 'blend':
            self.route_denom += v['overlap_population'] * len(row)
            self.route += v['overlap']
            self.verified_witnesses += v['verified_witnesses']
            for point in v['points']:
                j = PARTITION.index(point['route_class'])
                self.nominal_full_partitions[j].add(point['partition_sha256'])
                self.nominal_full_policies[j].add(point['policy_sha256'])

    def rule_rows(self, where):
        for j, rule in enumerate(PANEL):
            n, spans, lines = self.stats[:, j]
            yield dict(**where, rule=rule, axes=self.axes, directions=self.directions,
                       possible_signal_directions=self.axes * self.directions,
                       possible_states=self.states, passing_states=int(n),
                       passing_fraction=n / self.states, passing_intervals=int(spans),
                       passing_signal_directions=int(lines), passing_signals=int(self.active_axes[j]),
                       passing_directions=int(self.active_dir[:, j].sum()),
                       fixed_eligible_signal_directions=self.fixed_axes * self.directions,
                       passing_any_t_fixed_eligible=int(self.fixed_ever[0, j]),
                       passing_any_fixed_u=int(self.fixed_ever[1, j]),
                       intervals_eligible_for_fixed_u=int(self.fixed_intervals[0, j]),
                       intervals_containing_fixed_u=int(self.fixed_intervals[1, j]),
                       max_finite_width=self.width[j])

    def fixed_rows(self, where):
        if not self.fixed_axes:
            return
        for j, u in enumerate(t.LEVELS):
            for a, rule in enumerate(PANEL):
                denom = self.fixed_axes * self.directions
                yield dict(**where, u=u, rule=rule, possible_signal_directions=denom,
                           fixed_signals=self.fixed_axes, passing=int(self.fixed[j, a]),
                           passing_fraction=self.fixed[j, a] / denom,
                           signals_both_actions_all_three=int(self.fixed_image_both[j]),
                           **{f'mean_{key}_U': x / self.fixed_axes for key, x in
                              zip(SPLITS, self.fixed_coverage[j], strict=True)})

    def paired_rows(self, where):
        for comparator, (base, gained, lost) in self.paired.items():
            for j, u in enumerate(t.LEVELS):
                for a, rule in enumerate(PANEL):
                    yield dict(**where, u=u, rule=rule, comparator=comparator,
                               possible_pairs=self.paired_axes[comparator] * self.directions,
                               pure_pass=int(base[j, a]), blend_pass=int(base[j, a] - lost[j, a] + gained[j, a]),
                               both=int(base[j, a] - lost[j, a]), blend_only=int(gained[j, a]),
                               pure_only=int(lost[j, a]))

    def support_rows(self, where):
        if not self.support.any():
            return
        for j, possible in enumerate(self.support):
            for rule in FOCUS:
                yield dict(**where, rule=rule, libraries_with_both_actions=j,
                           possible_states=int(possible), passing_states=int(self.support_pass[PANEL.index(rule), j]))

    def overlap_rows(self, where):
        if not self.route_denom.any():
            return
        opportunities = self.route_denom[-len(PARTITION):].sum()
        for j, item in enumerate((*COMPARISONS, *PARTITION)):
            for k in FOCUS:
                rule = PANEL.index(k)
                yield dict(**where, rule=k, route=item, opportunities=int(opportunities),
                           class_states=int(self.route_denom[j]), passing=int(self.route[rule, j]),
                           distinct_full_partitions=(len(self.nominal_full_partitions[j - len(COMPARISONS)])
                                                     if k == 'spare_iso_omit' and item in PARTITION else ''),
                           distinct_full_policies=(len(self.nominal_full_policies[j - len(COMPARISONS)])
                                                   if k == 'spare_iso_omit' and item in PARTITION else ''))

    def fixed_overlap_rows(self, where):
        if not self.fixed_route_denom.any():
            return
        for i, u in enumerate(t.LEVELS):
            possible = self.fixed_route_denom[i, -len(PARTITION):].sum()
            for j, item in enumerate((*COMPARISONS, *PARTITION)):
                for key in FOCUS:
                    yield dict(**where, u=u, rule=key, route=item, opportunities=int(possible),
                               class_states=int(self.fixed_route_denom[i, j]),
                               passing=int(self.fixed_route[i, j, PANEL.index(key)]))


class Census:
    def __init__(self, roster, library_sizes):
        self.roster = roster
        for i, row in enumerate(roster):
            reverse = roster[int(row['opposite'])]
            ex.require(int(reverse['opposite']) == i and (row['low'], row['high']) == (reverse['high'], reverse['low']),
                       'P30 opposite directions must use the same two endpoint actions')
        self.library_sizes = library_sizes
        self.direction_groups = direction_groups(roster)
        self.groups = {}
        n = len(roster)
        self.direction_states = np.zeros((n, len(PANEL)), np.int64)
        self.direction_runs = np.zeros_like(self.direction_states)
        self.direction_active = np.zeros_like(self.direction_states)
        self.direction_width = np.zeros_like(self.direction_states, dtype=np.float64)
        self.witnesses = 0
        self.axes = []
        self.axis_fixed = []
        self.axis_overlap = []
        self.points = []
        self.intervals = []

    def add(self, v):
        meta = v['meta']
        v['library_sizes'] = self.library_sizes
        counts, runs = v['counts'], v['runs']
        self.direction_states += counts
        self.direction_runs += runs
        self.direction_active += counts > 0
        self.direction_width = np.maximum(self.direction_width, v['width'])
        self.witnesses += v['verified_witnesses']
        self.points.extend(v['points'])
        self.intervals.extend(v['intervals'])
        i = ex.INDEX[meta['signal']]
        origin = v['archive']
        n = len(self.roster)
        self.axes.append(dict(**meta, states_per_direction=v['size'], directions=n,
                              possible_states=n * v['size'], fixed_u_count=len(v['levels']),
                              distinct_fixed_states=len(np.unique(v['fixed_states'])),
                              scan_receipt=origin['source']['receipt'], extract_receipt=origin.get('receipt', ''),
                              extract_sha256=origin.get('sha256', ''),
                              P27_overlap_states=v['scan_overlap'], P27_overlap_raw_matches=v['scan_matched'],
                              verified_matches=v['verified_witnesses'],
                              **names(PANEL, counts.sum(0)),
                              **{f'states_{j}_mixed_libraries': int(x * n)
                                 for j, x in enumerate(v['library_support'])},
                              **{f'full_{j}_mixed_libraries': int(x)
                                 for j, x in enumerate(v['library_support_pass'][FULL])}))
        for j, k in enumerate(PANEL):
            self.axes[-1][k + '_directions'] = int((counts[:, j] > 0).sum())
            self.axes[-1][k + '_intervals'] = int(runs[:, j].sum())
            self.axes[-1][k + '_max_finite_width'] = float(v['width'][:, j].max())
            self.axes[-1][k + '_any_fixed_directions'] = int((v['fixed_intervals'][:, j] > 0).sum())
            self.axes[-1][k + '_intervals_with_fixed_u'] = int(v['fixed_intervals'][:, j].sum())
        if meta['method'] == 'blend':
            for j, key in enumerate(PANEL):
                if key in FOCUS:
                    self.axis_overlap.append(dict(signal=meta['signal'], rule=key, opportunities=n * v['size'],
                                                  passing=int(counts[:, j].sum()),
                                                  passing_new_relative_to_z=int(v['overlap'][j, -3:].sum()),
                                                  **names((*COMPARISONS, *PARTITION), v['overlap'][j]),
                                                  **{f'possible_{k}': int(n * x) for k, x in
                                                     zip((*COMPARISONS, *PARTITION), v['overlap_population'], strict=True)}))
        for j, u in enumerate(v['levels']):
            slot = v['fixed_states'][j]
            self.axis_fixed.append(dict(signal=meta['signal'], u=float(u), threshold=float(v['thresholds'][j]),
                                        state=int(slot), directions=n, **support_record(v['fixed_split'][j]),
                                        **names(PANEL, v['fixed'][:, j].sum(0)),
                                        **{f'mean_{k}': m for k, m in
                                           zip(MARGINS, v['fixed_margins'][:, j].mean(0), strict=True)}))
        for a in axis_groups(*t.SIGNALS[i]):
            for d, idx in self.direction_groups.items():
                if d != ('all', 'all') and a[0] not in ('all', 'method', 'sign', 'signed_magnitude', 'alpha'):
                    continue
                key = (a, d)
                if key not in self.groups:
                    self.groups[key] = Population(len(idx))
                self.groups[key].add(idx, v, d == ('all', 'all'))

    def factor_rows(self, selector):
        for (a, d), p in sorted(self.groups.items()):
            yield from selector(p, dict(axis_factor=a[0], axis_group=a[1],
                                        direction_factor=d[0], direction_group=d[1]))

    def fixed_margin_rows(self):
        for (a, d), p in sorted(self.groups.items()):
            if d != ('all', 'all') or not p.fixed_axes:
                continue
            for j, u in enumerate(t.LEVELS):
                n = p.fixed_axes * p.directions
                yield dict(axis_factor=a[0], axis_group=a[1], u=u, possible_signal_directions=n,
                           **{f'mean_{k}': m / n for k, m in zip(MARGINS, p.fixed_margin[j], strict=True)})

    def direction_rows(self):
        possible = sum(v['states_per_direction'] for v in self.axes)
        for j, row in enumerate(self.roster):
            for i, rule in enumerate(PANEL):
                yield dict(**{k: row[k] for k in ('row', 'arm', 'low', 'high', 'opposite', 'single', 'changes')},
                           rule=rule, possible_signals=len(self.axes), possible_states=possible,
                           passing_states=int(self.direction_states[j, i]),
                           passing_signals=int(self.direction_active[j, i]),
                           passing_intervals=int(self.direction_runs[j, i]),
                           max_finite_width=self.direction_width[j, i])

    def action_rows(self):
        possible = sum(v['states_per_direction'] for v in self.axes)
        positions = defaultdict(list)
        for i, row in enumerate(self.roster):
            for side in ('low', 'high'):
                positions[side, row[side]].append(i)
        for (side, name), lines in sorted(positions.items()):
            for j, rule in enumerate(PANEL):
                winners = [i for i in lines if self.direction_active[i, j]]
                yield dict(action=name, side=side, rule=rule, signals=len(self.axes), directions=len(lines),
                           possible_signal_directions=len(self.axes) * len(lines),
                           possible_states=possible * len(lines), passing_directions=len(winners),
                           passing_states=int(self.direction_states[lines, j].sum()),
                           passing_intervals=int(self.direction_runs[lines, j].sum()))

    def tables(self, controls):
        yield 'controls', controls
        yield 'signals', self.axes
        yield 'directions', self.direction_rows()
        yield 'actions', self.action_rows()
        yield 'action_support', self.factor_rows(Population.support_rows)
        yield 'populations', self.factor_rows(Population.rule_rows)
        yield 'fixed_signals', self.axis_fixed
        yield 'fixed_populations', self.factor_rows(Population.fixed_rows)
        yield 'fixed_margins', self.fixed_margin_rows()
        yield 'fixed_paired', self.factor_rows(Population.paired_rows)
        yield 'route_overlap_signals', self.axis_overlap
        yield 'route_overlap_population', self.factor_rows(Population.overlap_rows)
        yield 'route_overlap_fixed', self.factor_rows(Population.fixed_overlap_rows)
        yield 'complete_intervals', self.intervals
        yield 'complete_points', self.points


def source_files():
    return {name: t.hashfile(t.HERE / name) for name in SOURCES}


def point_data(axis):
    return dict(line=axis['line'], state=axis['state'], readout=readouts(axis, 'point'),
                omission=omission_readout(axis), fixed=axis['fixed'])


def archive_anchors(receipt):
    anchors = {}
    for i, (kind, _, _, _) in enumerate(t.SIGNALS):
        if kind != 'blend':
            name = t.NAMES[i]
            axis = ex.read(name, receipt, FIELDS)
            anchors[i] = anchor(axis, point_data(axis))
    ex.require(len(anchors) == len(t.Z) + 2 * len(t.CODES), 'P30 pure-axis cover')
    return anchors


def smoke_anchors(source, named):
    anchors = {}
    for i, (kind, _, _, _) in enumerate(t.SIGNALS):
        if kind != 'blend':
            name = t.NAMES[i]
            if name in named:
                axis = named[name][0]
                anchors[i] = anchor(axis, point_data(axis))
            else:
                _, _, _, axis, _ = ex.signal_source(source, name)
                anchors[i] = anchor(axis)
    return anchors


def one(name):
    receipt, anchors, roster, reference, scan_dir = OWNER
    axis = ex.read(name, receipt, FIELDS)
    archive = receipt['grid'][name]
    signed, _ = ex.signed_json(scan_dir / 'signals' / name / 'accepted.json', archive['source']['receipt'])
    ex.require(signed['signal'] == name, 'P30 signed scan signal name')
    return per_axis(name, axis, archive, anchors, roster, reference, signed['stats'])


def table_chunks(rows, limit):
    rows = iter(rows)
    while batch := list(islice(rows, limit)):
        yield batch


def write_tables(destination, tables, verify):
    files = {}
    for table, rows in tables:
        chunks = table_chunks(rows, 4000 if table == 'complete_points' else 8000)
        batch = next(chunks, None)
        i = 1
        while batch is not None:
            tail = next(chunks, None)
            key = table if i == 1 and tail is None else f'{table}-{i:03d}'
            rec = t.checked_csv(destination / (key + '.csv'), batch, verify)
            ex.require(rec['bytes'] < 5 * 2**20, 'P30 table exceeds 5 MiB ' + key)
            files[key] = rec
            batch = tail
            i += 1
    return files


def save_receipt(path, record, verify):
    raw = encode(record) + b'\n'
    if not verify and not path.exists():
        with path.open('xb') as dest:
            dest.write(raw)
    ex.require(path.read_bytes() == raw, 'P30 table receipt changed ' + str(path))


def headline(census):
    p = census.groups[('all', 'all'), ('all', 'all')]
    methods = {}
    for a, d in sorted(census.groups):
        if a[0] not in ('method', 'sign', 'signed_magnitude') or d != ('all', 'all'):
            continue
        group = census.groups[a, d]
        methods['/'.join(a)] = dict(axes=group.axes, directions=group.directions,
                                    possible_states=group.states,
                                    passed=names(PANEL, group.stats[0]),
                                    fixed_passed={key: group.fixed[:, PANEL.index(key)].tolist() for key in FOCUS},
                                    route_partition=(names(PARTITION, group.route[FULL, -len(PARTITION):])
                                                     if group.route_denom.any() else None),
                                    full_new_relative_to_z=(int(group.route[FULL, -3:].sum())
                                                            if group.route_denom.any() else None),
                                    verified_matches=group.verified_witnesses)
    return dict(states=p.states, passed=names(PANEL, p.stats[0]), complete_points=len(census.points),
                complete_intervals=int(p.stats[1, FULL]), methods=methods)


def run(workers, destination, verify):
    global OWNER
    t.install()
    ex.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'P30 CPU tables')
    scripts = source_files()
    extracted, receipt = ex.check()
    source = extracted / 'accepted.json'
    origin = t.hashfile(source)
    ex.require(t.load(source) == receipt, 'P30 extraction receipt changed during check')
    scan = t.run_dir(t.TAG) / 'accepted.json'
    ex.match_file(scan, receipt['source'])
    roster = t.roster()
    sizes = receipt['design']['image_counts']
    library_sizes = np.asarray([sizes['cal-' + d] + sizes['test-' + d] for d in t.DS])
    census = Census(roster, library_sizes)
    anchors = archive_anchors(receipt)
    reference, controls, seal = static_controls()
    OWNER = receipt, anchors, roster, reference, scan.parent
    try:
        with mp.get_context('fork').Pool(workers) as pool:
            for i, v in enumerate(pool.imap(one, t.NAMES), 1):
                census.add(v)
                if i <= 3 or i % 50 == 0 or i == len(t.NAMES):
                    print('P30 summarized', i, len(t.NAMES), v['meta']['signal'],
                          len(v['points']), v['verified_witnesses'], flush=True)
    finally:
        OWNER = None
    result = headline(census)
    ex.require(len(census.axes) == len(t.NAMES) and result['states'] == receipt['stats']['states']
               and all(result['passed'][key] == receipt['stats'][key] for key in PANEL)
               and result['complete_points'] == result['passed']['spare_iso_omit']
               and len(census.intervals) == sum(census.direction_runs[:, INTERVAL_RULES].sum(0)),
               'P30 table census denominators and signed pass totals')
    ex.match_file(source, origin)
    ex.match_file(scan, receipt['source'])
    ex.require(scripts == source_files() and t.hashfile(t.scan.LOCK) == seal['seal'],
               'P30 table source identity')
    if not verify:
        destination.mkdir(exist_ok=True, parents=True)
    files = write_tables(destination, census.tables(controls), verify)
    record = dict(extraction_sha256=origin, scan_sha256=receipt['source'],
                  run=receipt['design']['run'], scripts=scripts, reference=seal, fixed_u=list(t.LEVELS),
                  phase_order=list(SPLITS), image_counts=sizes, panels=list(PANEL),
                  scans=dict(P27_overlap_states=receipt['stats']['duplicates'],
                             P27_overlap_raw_matches=receipt['stats']['matches']),
                  definitions=dict(
                      evidence='local-measurement on the same three development libraries',
                      nominal_state='one signal, one directed endpoint pair and one joint threshold state',
                      interval='maximal adjacent passing states with threshold in (left, right]',
                      finite_width='largest finite passing interval width in original threshold units',
                      fixed=('u is preset; t=u*sqrt(1+alpha^2) for z or blends, t=u for cstar; '
                             'raw c has no fixed grid'),
                      fixed_pair='same u and direction; the pure cstar control uses its prescribed increasing score',
                      match=('identical U membership across all six ordered splits, '
                             'or its exact complement with swapped endpoints'),
                      distinct_partition='SHA-256 of the full six-split gate bitmap with polarity canonicalized',
                      distinct_policy='SHA-256 of ordered endpoint names and their complete six-split assignment',
                      mixed_library='both L and U assigned to at least one image among that library’s cal and test rows',
                      precedence=list(PARTITION),
                      overlaps=('witness checks can repeat a policy across comparison scopes; '
                                'route_class is exclusive for each grid point; a canonical policy can '
                                'appear in multiple direct or swapped classes'),
                      new_assignment=('no surveyed z, cstar or raw c can reproduce the allocation '
                                      'with either orientation'),
                      auc_tolerance=t.TOL,
                      KSDD2_ap_margin='floating-point margin for description; the signed panel includes exact AP comparisons',
                      omissions='minimum margin across individual product deletions within the indicated library'),
                  result=result, tables=files)
    save_receipt(destination / 'accepted.json', record, verify)
    print('P30 tables accepted', verify, result['states'], result['complete_points'],
          len(files), destination / 'accepted.json', flush=True)


def smoke(signals):
    """Read already signed constituent signals even when the formal aggregate is still running."""
    t.install()
    source = ex.authenticate(False)
    inputs = source[1]
    roster = t.roster()
    library_sizes = np.asarray([inputs['image_counts']['cal-' + d] + inputs['image_counts']['test-' + d]
                                for d in t.DS])
    census = Census(roster, library_sizes)
    named = {name: ex.build(source, name) for name in signals}
    anchors = smoke_anchors(source, named)
    reference, _, _ = static_controls()
    for name, (axis, origin, stats) in named.items():
        archive = dict(source=origin, states=len(axis['line']), segments=len(axis['segments']))
        v = per_axis(name, axis, archive, anchors, roster, reference, stats)
        census.add(v)
        audited = names(PANEL, v['counts'].sum(0))
        ex.require(all(audited[k] == stats[k] for k in PANEL), 'P30 smoke counts')
        print(encode(dict(signal=name, directions=len(roster), states=len(axis['joint']) * len(roster),
                          passed=audited, full_intervals=int(v['runs'][:, FULL].sum()),
                          full_route_classes=(names(PARTITION, v['overlap'][FULL, -len(PARTITION):])
                                              if v['meta']['method'] == 'blend' else None),
                          fixed_full=v['fixed'][:, :, FULL].sum(0).tolist(),
                          checked_equivalent_readouts=v['verified_witnesses'])).decode(), flush=True)
    result = headline(census)
    print(encode(dict(mode='partial_smoke', **result)).decode(), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--output', type=Path, default=PUBLIC)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true', help='recompute signed tables and compare all bytes')
    mode.add_argument('--smoke', nargs='+', metavar='RBNNNN', help='audit named signed signals in memory')
    args = cli.parse_args()
    if args.workers < 1:
        cli.error('--workers must be positive')
    if args.smoke is None:
        destination = args.output.resolve()
        if destination != PUBLIC.resolve() and (t.R / 'tmp').resolve() not in destination.parents:
            cli.error('--output must be the standard panorama path or a directory below E006 scratch')
        run(args.workers, destination, args.verify)
    elif len(set(args.smoke)) != len(args.smoke) or any(name not in ex.INDEX for name in args.smoke):
        cli.error('provide unique named signals from the signed P30 design')
    else:
        smoke(args.smoke)

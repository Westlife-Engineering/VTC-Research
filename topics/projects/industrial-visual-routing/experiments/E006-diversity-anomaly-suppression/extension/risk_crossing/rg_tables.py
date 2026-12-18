"""P31 census of rules, fixed readouts and four-way A substitutions."""
from argparse import ArgumentParser
from collections import defaultdict
import fcntl
from io import BytesIO
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

import rg_data as g
import rg_extract as ex
from common6 import encode

PUBLISHED = g.OUT / 'panorama'
RECEIPTS = g.ROOT / 'panorama'
PANELS = g.PANEL
N = len(g.ACTIONS)
P = len(PANELS)
Z = len(g.LEVELS)
BIT = np.uint32(1) << np.arange(P, dtype=np.uint32)
MASKS = np.arange(16, dtype=np.uint8)
MEMBERS = (MASKS[:, None] & (1 << np.arange(4))) != 0
A_LABELS = ('original', 'A5_1', 'A5_3', 'A5_5')
A_NAMES = dict(zip(g.BKG, A_LABELS, strict=True))
WINDOW = (0, 1, 3, 5)
FEATURES = ('VisA_micro_tp', 'VisA_fp', 'VisA_auc', 'MVTec_micro_tp', 'MVTec_fp',
            'MVTec_auc', 'KSDD2_ap')
FIELDS = ('joint', 'thresholds', 'fixed_state', 'counts', 'runs', 'segments', 'fixed',
          *(d + '_fixed' for d in g.DS), *ex.SPLIT_FIELDS, *ex.MASK_FIELDS)
FOCUS = ('raw', 'spare_iso_omit', 'drop_both')
SOURCES = ('rg_tables.py', 'test_rg_tables.py', 'rg_extract.py', 'rg_data.py', 'rg_compact.py',
           'PLAN.md', '../../runtime.sh', '../gate_limits/limit_scan.py', '../gate_limits/limit_screen.py',
           '../operations/control.py')
SOURCE = None


def layout():
    """Each quartet has a shared L, U and U-side and each of the four B values."""
    labels = g.labels()
    by_key = {tuple(row[k] for k in ('low', 'upper', 'other', 'side')): i
              for i, row in enumerate(labels)}
    backgrounds = [row for row in labels if row['type'] == 'cross' and row['other'] == 'ST']
    quartet = np.array([[by_key[row['low'], row['upper'], a, row['side']] for a in g.BKG]
                        for row in backgrounds])
    g.require(quartet.shape == (100, 4) and np.array_equal(
        np.sort(quartet.ravel()), [i for i, row in enumerate(labels) if row['type'] == 'cross']),
        'P31 same-position quartet')
    return labels, backgrounds, quartet


LABELS, BACKGROUNDS, QUARTET = layout()


def factors(rows, cross=False):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        low, upper, side, kind = (row[k] for k in ('low', 'upper', 'side', 'type'))
        other_side = g.SIDES[1 - g.SIDES.index(side)]
        upper_diversity = {'OO': 'original_D', 'RO': 'D1'}.get(upper.split('_')[1])
        values = [('all', 'all'), ('other_side', other_side),
                  ('low_action', low), ('upper_action', upper),
                  ('upper_D', upper_diversity), ('upper_beta_C', upper.split('_')[-1]),
                  ('other_side_upper_D', other_side + '/' + upper_diversity)]
        if not cross:
            a = A_NAMES.get(row['other'], 'low_action')
            values.extend([('direction_type', kind), ('other_A', a),
                           ('type_other_side', kind + '/' + other_side),
                           ('type_other_A', kind + '/' + a),
                           ('A_other_side', a + '/' + other_side)])
        for key in values:
            groups[key].append(i)
    return {key: np.asarray(indexes) for key, indexes in groups.items()}


DIRECTION_GROUPS = factors(LABELS)
CROSS_GROUPS = factors(BACKGROUNDS, cross=True)


def axis_groups(name):
    risk, cp, method, cut = g.SETTINGS[ex.INDEX[name]]
    return [('all', 'all'), ('risk', risk), ('concentration', cp), ('cut_method', method),
            ('risk_concentration_method', '/'.join((risk, cp, method))),
            ('cut', f'{method}/{cut:g}')]


def axis_metadata(name):
    risk, cp, method, cut = g.SETTINGS[ex.INDEX[name]]
    return dict(axis=name, risk=risk, concentration=cp, cut_method=method, cut=cut)


def bitmap_parts(bitmap):
    return (bitmap[..., None] & BIT) != 0


def fixed_modes(bitmap, quartet=QUARTET):
    bits = bitmap_parts(bitmap[quartet])
    return (bits * (1 << np.arange(4))[None, :, None, None]).sum(1).transpose(2, 0, 1)


def count_modes(codes, width=16):
    """Histogram of the last dimension's integer subset codes."""
    shape = codes.shape[:-1]
    offset = np.arange(np.prod(shape), dtype=np.int64).reshape(shape) * width
    return np.bincount((codes + offset[..., None]).ravel(),
                       minlength=offset.size * width).reshape(*shape, width)


def crossing(segments, size, fixed_state, three_last, quartet=QUARTET, panels=P):
    """XOR interval boundaries at coincident events and count maximal exact patterns."""
    groups = len(quartet)
    number = panels * groups
    stride = size + 1
    group_for_line = np.full(int(max(quartet.max(), segments[:, 0].max(initial=0))) + 1, -1)
    bit_for_line = np.zeros(len(group_for_line), dtype=np.uint8)
    group_for_line[quartet] = np.arange(groups)[:, None]
    bit_for_line[quartet] = np.uint8(1) << np.arange(4, dtype=np.uint8)
    take = group_for_line[segments[:, 0]] >= 0
    line, panel, first, last = segments[take].astype(np.int64).T
    key = panel * groups + group_for_line[line]
    start = key * stride + first
    stop = key * stride + last + 1
    boundaries = (np.arange(number + 1, dtype=np.int64) * stride)
    at = np.r_[boundaries, start, stop]
    change = np.r_[np.zeros(len(boundaries), dtype=np.uint8),
                   bit_for_line[line], bit_for_line[line]]
    order = np.argsort(at, kind='stable')
    at, change = at[order], change[order]
    distinct = np.r_[0, np.flatnonzero(at[1:] != at[:-1]) + 1]
    event = at[distinct]
    toggles = np.bitwise_xor.reduceat(change, distinct)
    # Each group returns to zero at its exclusive end before the next group starts.
    kept = (toggles != 0) | (event % stride == 0) | (event % stride == size)
    event, toggle = event[kept], toggles[kept]
    mode = np.bitwise_xor.accumulate(toggle)
    block, pos = np.divmod(event[:-1], stride)
    take = pos < size
    begin = pos[take]
    end = np.minimum(pos + np.diff(event), size)[take]
    block, modes = block[take], mode[:-1][take]
    length = end - begin
    g.require((length > 0).all() and np.all(mode[event % stride == size] == 0),
              'P31 closed A interval events')

    def histogram(weights):
        return np.bincount(block * 16 + modes, weights=weights,
                           minlength=number * 16).astype(np.int64).reshape(panels, groups, 16)

    inside = np.maximum(0, np.minimum(end, three_last + 1) - np.maximum(begin, 1))
    states = histogram(length)
    runs = histogram(None)
    three = histogram(inside)
    points = boundaries[:-1, None] + fixed_state
    observed = mode[np.searchsorted(event, points, side='right') - 1].reshape(panels, groups, -1)
    g.require(np.all(states.sum(-1) == size) and np.all(three.sum(-1) == max(0, three_last))
              and np.all(three <= states), 'P31 A-pattern interval totals')
    return states, runs, three, observed, (block, begin, end, modes)


def observed_actions(axis):
    """Three distinct endpoints can contribute when L and both H sides have input rows."""
    ends = [max(axis[key][axis[mask] == side].max(initial=-np.inf)
                for key, mask in zip(ex.SPLIT_FIELDS, ex.MASK_FIELDS, strict=True))
            for side in (False, True)]
    last = np.searchsorted(axis['joint'], min(ends))
    return min(len(axis['joint']) - 2, int(last))


def metrics(axis):
    rank = len(ex.COUNTS)
    auc = rank + ex.RANKS.index('auc')
    ap = rank + ex.RANKS.index('ap')
    return np.concatenate((*[axis[d + '_fixed'][..., [0, 1, auc]] for d in (g.V, g.M)],
                           axis[g.K + '_fixed'][..., [ap]]), axis=-1)


def against(values, reference):
    """Positive deltas use raw units, and either library's FP gate allows equality."""
    d = values - reference
    va = (d[..., 0] > 0) & (d[..., 1] <= 0) & (d[..., 2] >= -g.TOL)
    mt = (d[..., 3] > 0) & (d[..., 4] <= 0) & (d[..., 5] >= -g.TOL)
    k = d[..., 6] > g.TOL
    va_strict = va & (d[..., 2] > g.TOL)
    mt_strict = mt & (d[..., 5] > g.TOL)
    wins = np.stack((va, mt, k, va & mt, va & mt & k, va_strict & mt_strict & k,
                     np.abs(d[..., 6]) <= g.TOL), axis=-1)
    return d, wins


WIN_NAMES = ('VisA_win', 'MVTec_win', 'KSDD2_AP_win', 'dual_win', 'dual_K_win',
             'strict_dual_K_win', 'KSDD2_AP_within_tolerance')


def baseline():
    """The P23 seal binds the P22 source tables and their run receipts."""
    stamp = g.scan.check()
    fields = ('micro_tp', 'fp', 'auroc')
    seal = g.load(g.scan.LOCK)['design']['reports']
    rows = {}
    sources = {}
    for d in g.DS:
        for key in sorted(seal):
            if not key.startswith(d + '/quality_'):
                continue
            path = g.scan.P22 / key
            for row in g.csv_rows(path):
                if row['arm'] == 'ST':
                    g.require(d not in rows and g.hashfile(path) == seal[key], 'P31 original ST source')
                    rows[d] = row
                    sources[d] = dict(path=key, sha256=seal[key], index=row['index'])
    g.require(set(rows) == set(g.DS), 'P31 original ST coverage')
    values = [float(rows[d][m]) for d in (g.V, g.M) for m in fields]
    values.append(float(rows[g.K]['ap']))
    return np.asarray(values), dict(stamp=stamp, seal=g.hashfile(g.scan.LOCK), source_rows=sources,
                                    values=dict(zip(FEATURES, values, strict=True)))


def per_axis(name, axis, stats, reference):
    joint, levels, fstate = (axis[k] for k in ('joint', 'thresholds', 'fixed_state'))
    g.require(np.array_equal(levels, g.LEVELS) and np.array_equal(fstate, np.searchsorted(joint, levels)),
              'P31 correct fixed levels')
    counts, runs, segments, bitmap = (axis[k] for k in ('counts', 'runs', 'segments', 'fixed'))
    ex.verify_segments(segments, counts, runs, bitmap, {'joint': joint, 'fixed': fstate}, N, stats)
    last = observed_actions(axis)
    fixed_three = (fstate >= 1) & (fstate <= last)
    states, spans, three, fixed, events = crossing(segments, len(joint), fstate, last)
    g.require(np.array_equal(states @ MEMBERS, counts[QUARTET].transpose(2, 0, 1))
              and np.array_equal(fixed, fixed_modes(bitmap)),
              'P31 quartet marginal counts and fixed projection')
    # If B is unused, changing A in B preserves all comparable route outcomes.
    b_max = {}
    for side in g.SIDES:
        want = side == 'concentrated'
        b_max[side] = max(axis[key][axis[mask] == want].max(initial=-np.inf)
                          for key, mask in zip(ex.SPLIT_FIELDS, ex.MASK_FIELDS, strict=True))
    b_last = np.asarray([np.searchsorted(joint, b_max[g.SIDES[1 - g.SIDES.index(row['side'])]])
                         for row in BACKGROUNDS])
    block, _, end, modes = events
    g.require(not np.any((end - 1 > b_last[block % len(QUARTET)]) & ~np.isin(modes, (0, 15))),
              'P31 continuous A inactive equality')
    unequal = ~np.isin(fixed, (0, 15))
    g.require(not np.any(unequal & (fstate > b_last[:, None])), 'P31 fixed A inactive equality')

    fixed_values = metrics(axis)
    g.require(fixed_values.shape == (N, Z, len(FEATURES)) and np.isfinite(fixed_values).all(),
              'P31 fixed quality')
    delta, wins = against(fixed_values, reference)
    route_delta = np.zeros_like(delta)
    route_wins = np.zeros_like(wins)
    route_delta[QUARTET], route_wins[QUARTET] = against(
        fixed_values[QUARTET], fixed_values[QUARTET[:, :1]])
    g.require(not route_delta[QUARTET[:, 0]].any() and
              not np.any(route_delta[QUARTET] * (fstate > b_last[:, None])[:, None, :, None]),
              'P31 fixed quality follows active A')
    fixed_bits = bitmap_parts(bitmap)
    present = counts[QUARTET].transpose(2, 0, 1) > 0
    ever = (present * (1 << np.arange(4))).sum(-1).astype(np.uint8)
    return dict(name=name, size=len(joint), three_last=last, fixed_state=fstate,
                fixed_three=fixed_three, counts=counts, runs=runs, fixed_bits=fixed_bits,
                states=states, spans=spans, three=three, fixed=fixed, ever=ever,
                delta=delta, wins=wins, route_delta=route_delta, route_wins=route_wins)


def rule_rows(where, vectors, states, pairs):
    for j, rule in enumerate(PANELS):
        yield dict(**where, rule=rule, state_opportunities=states, axis_direction_pairs=pairs,
                   pass_states=vectors[0, j], pass_intervals=vectors[1, j],
                   pairs_with_pass=vectors[2, j], **{f'pass_z_{z:g}': x for z, x in
                       zip(g.LEVELS, vectors[3:, j], strict=True)})


def pattern_row(where, counts):
    original, *a5 = counts @ MEMBERS
    row = dict(**where, opportunities=counts.sum(), any_pass=counts[1:].sum(), all_four=counts[15],
               original=original, **dict(zip(A_LABELS[1:], a5, strict=True)))
    for i, key in enumerate(A_LABELS[1:], 1):
        a_bit = MEMBERS[:, i]
        row[key + '_with_original'] = counts[a_bit & MEMBERS[:, 0]].sum()
        row[key + '_gained'] = counts[a_bit & ~MEMBERS[:, 0]].sum()
        row[key + '_lost'] = counts[~a_bit & MEMBERS[:, 0]].sum()
    row.update({f'pattern_{i:04b}': x for i, x in enumerate(counts)})
    return row


def factor_key(axis, direction):
    return dict(axis_factor=axis[0], axis_group=axis[1],
                direction_factor=direction[0], direction_group=direction[1])


def positions(rows=BACKGROUNDS):
    for row in rows:
        yield dict(original_arm=row['arm'], low=row['low'], upper=row['upper'],
                   B_side=g.SIDES[1 - g.SIDES.index(row['side'])])


def quality_rows(where, values, wins, size, matched):
    for baseline_name, count, vv, ww in zip(('ST', 'matched_ST'), (size, matched), values, wins, strict=True):
        if not count:
            continue
        for z, delta, win in zip(g.LEVELS, vv / count, ww, strict=True):
            yield dict(**where, baseline=baseline_name, z=z, opportunities=count,
                       **{f'mean_delta_{key}': f'{value:.12g}' for key, value in zip(FEATURES, delta, strict=True)},
                       **dict(zip(WIN_NAMES, win, strict=True)))


class Totals:
    def __init__(self):
        self.rule_dir = np.zeros((N, 3 + Z, P), dtype=np.int64)
        self.delta_dir = np.zeros((N, 2, Z, len(FEATURES)))
        self.wins_dir = np.zeros((N, 2, Z, len(WIN_NAMES)), dtype=np.int64)
        self.rules = {}
        self.quality = {}
        self.crosses = {}
        self.independent = {}
        self.pooled = {}
        self.best = {}
        self.axes = []
        self.axis_rules = []
        self.axis_quality = []
        self.axis_cross = []
        self.axis_fixed_cross = []
        self.position_cross = np.zeros((3, P, len(QUARTET), 16), dtype=np.int64)
        self.position_fixed = np.zeros((2, P, len(QUARTET), Z, 16), dtype=np.int64)
        self.axis_size = defaultdict(int)
        self.axis_n = defaultdict(int)

    def add(self, v, source):
        name, size = v['name'], v['size']
        a_groups = axis_groups(name)
        loc = g.NAMES.index(name)
        self.axes.append(dict(**axis_metadata(name), states=size, three_action_states=v['three_last'],
                              archive_sha256=source['sha256'], archive_receipt=source['receipt'],
                              **{f'state_z_{z:g}': s for z, s in zip(g.LEVELS, v['fixed_state'], strict=True)}))
        rules = np.concatenate((v['counts'][:, None], v['runs'][:, None], (v['counts'] > 0)[:, None],
                                v['fixed_bits']), axis=1)
        all_rules = rules.sum(0)
        self.rule_dir += rules
        self.axis_rules.extend(rule_rows(dict(axis=name), all_rules, N * size, N))

        delta = np.stack((v['delta'], v['route_delta']), axis=1)
        wins = np.stack((v['wins'], v['route_wins']), axis=1)
        self.delta_dir += delta
        self.wins_dir += wins
        self.axis_quality.extend(quality_rows(dict(axis=name), delta.sum(0), wins.sum(0),
                                              N, QUARTET.size))

        fixed_patterns = np.eye(16, dtype=np.uint8)[v['fixed']]
        fixed_three = fixed_patterns * v['fixed_three'][None, None, :, None]
        whole = np.stack((v['states'], v['spans'], v['three']))
        fixed = np.stack((fixed_patterns, fixed_three))
        self.position_cross += whole
        self.position_fixed += fixed
        ever = v['ever']
        for j, rule in enumerate(PANELS):
            self.axis_cross.append(pattern_row(dict(axis=name, rule=rule,
                three_action_opportunities=v['three'][j].sum(), exact_pattern_intervals=v['spans'][j].sum()),
                v['states'][j].sum(0)))
            if rule in FOCUS:
                for k, z in enumerate(g.LEVELS):
                    self.axis_fixed_cross.append(pattern_row(dict(axis=name, rule=rule, z=z,
                        three_action_opportunities=fixed_three[j, :, k].sum()), fixed_patterns[j, :, k].sum(0)))

        rule_groups = {key: rules[ix].sum(0) for key, ix in DIRECTION_GROUPS.items()}
        quality_groups = {key: (delta[ix].sum(0), wins[ix].sum(0)) for key, ix in DIRECTION_GROUPS.items()}
        cross_groups = {key: (whole[:, :, ix].sum(2), fixed[:, :, ix].sum(2), count_modes(ever[:, ix]))
                        for key, ix in CROSS_GROUPS.items()}

        for a in a_groups:
            self.axis_size[a] += size
            self.axis_n[a] += 1
            for key, totals in rule_groups.items():
                if key == ('all', 'all') or a[0] in ('all', 'risk', 'concentration', 'cut_method'):
                    self.combine(self.rules, (a, key), totals)
                    self.combine(self.quality, (a, key), *quality_groups[key])
            for key, (counts, bitmap, axis_ever) in cross_groups.items():
                if key == ('all', 'all') or a[0] in ('all', 'cut_method'):
                    self.combine(self.crosses, (a, key), counts, bitmap)
                    self.combine(self.independent, (a, key), axis_ever)
            if a[0] in ('all', 'risk', 'concentration', 'cut_method', 'risk_concentration_method'):
                if a not in self.pooled:
                    self.pooled[a] = (ever.copy(), v['fixed'].copy())
                else:
                    pooled_ever, pooled_fixed = self.pooled[a]
                    pooled_ever |= ever
                    pooled_fixed |= v['fixed']
                supports = v['counts'][QUARTET]
                # Maximal support fraction defines the separate best placement of each A.
                best = supports.argmax(0)
                candidates = supports.max(0)
                score = candidates / size
                if a not in self.best:
                    self.best[a] = (score, candidates, np.full(best.shape, loc), QUARTET[best, np.arange(4)[:, None]])
                else:
                    ratio, hits, origin, lines = self.best[a]
                    better = score > ratio
                    ratio[better], hits[better], origin[better] = score[better], candidates[better], loc
                    lines[better] = QUARTET[best, np.arange(4)[:, None]][better]

    @staticmethod
    def combine(dest, key, *values):
        if key not in dest:
            dest[key] = tuple(value.copy() for value in values)
        else:
            for total, value in zip(dest[key], values, strict=True):
                total += value

    def tables(self):
        yield 'axes', self.axes
        yield 'axis_rules', self.axis_rules
        yield 'axis_fixed_quality', self.axis_quality
        yield 'crossing_axes', self.axis_cross
        yield 'crossing_axes_fixed', self.axis_fixed_cross
        total = self.axis_size['all', 'all']
        axes = len(self.axes)
        yield 'direction_rules', (rec for i, row in enumerate(LABELS) for rec in rule_rows(
            dict(arm=row['arm'], low=row['low'], upper=row['upper'], other=row['other'],
                 B_side=g.SIDES[1 - g.SIDES.index(row['side'])], direction_type=row['type']),
            self.rule_dir[i], total, axes))
        yield 'rule_factors', (rec for (a, key), (values,) in self.rules.items()
            for rec in rule_rows(factor_key(a, key), values,
                                 self.axis_size[a] * len(DIRECTION_GROUPS[key]),
                                 self.axis_n[a] * len(DIRECTION_GROUPS[key])))
        yield 'fixed_direction_quality', (rec for i, row in enumerate(LABELS) for rec in quality_rows(
            dict(arm=row['arm']), self.delta_dir[i], self.wins_dir[i], axes, axes * (row['type'] == 'cross')))
        yield 'fixed_factor_quality', (rec for (a, key), (values, wins) in self.quality.items()
            for rec in quality_rows(factor_key(a, key), values, wins, self.axis_n[a] * len(DIRECTION_GROUPS[key]),
                self.axis_n[a] * sum(LABELS[i]['type'] == 'cross' for i in DIRECTION_GROUPS[key])))
        yield 'crossing_continuous', (pattern_row(dict(**factor_key(a, key), rule=rule,
                population=population), counts[k, j])
            for (a, key), (counts, _) in self.crosses.items() for j, rule in enumerate(PANELS)
            for k, population in enumerate(('state', 'interval', 'three_actions_state')))
        yield 'crossing_fixed', (pattern_row(dict(**factor_key(a, key), rule=rule,
                population=population, z=z), fixed[k, j, slot])
            for (a, key), (_, fixed) in self.crosses.items() for j, rule in enumerate(PANELS)
            for slot, z in enumerate(g.LEVELS) for k, population in enumerate(('all', 'three_actions')))
        yield 'crossing_positions', (pattern_row(dict(**loc, rule=rule,
               population=population), self.position_cross[k, j, i])
            for i, loc in enumerate(positions()) for j, rule in enumerate(PANELS)
            for k, population in enumerate(('state', 'interval', 'three_actions_state')))
        yield 'crossing_fixed_positions', (pattern_row(dict(**loc, rule=rule, z=z,
               population=population), self.position_fixed[k, j, i, slot])
            for i, loc in enumerate(positions()) for j, rule in enumerate(PANELS) if rule in FOCUS
            for slot, z in enumerate(g.LEVELS) for k, population in enumerate(('all', 'three_actions')))
        yield 'crossing_independent', self.independent_rows()
        yield 'best_placements', self.best_rows()
        yield 'baseline', [dict(metric=name, value=value) for name, value in
                           zip(FEATURES, self.reference, strict=True)]

    def independent_rows(self):
        for (a, key), (values,) in self.independent.items():
            for rule, counts in zip(PANELS, values, strict=True):
                yield pattern_row(dict(**factor_key(a, key), rule=rule,
                    scope='within_axis_quartet_allow_each_A_own_z', z=''), counts)
        for a, (ever, fixed) in self.pooled.items():
            # These rows may pool CP, risk axes and z. Each quartet still fixes L, U and B side.
            values = count_modes(ever)
            snapshots = count_modes(fixed.transpose(0, 2, 1))
            loc = factor_key(a, ('all', 'all'))
            for j, rule in enumerate(PANELS):
                yield pattern_row(dict(**loc, rule=rule, scope='within_quartet_each_A_own_axis_z', z=''), values[j])
                for k, z in enumerate(g.LEVELS):
                    yield pattern_row(dict(**loc, rule=rule, scope='within_quartet_each_A_own_axis', z=z),
                                      snapshots[j, k])

    def best_rows(self):
        size = {row['axis']: row['states'] for row in self.axes}
        for a, (ratios, counts, origin, lines) in self.best.items():
            for k, label in enumerate(A_LABELS):
                for j, rule in enumerate(PANELS):
                    name = g.NAMES[origin[k, j]]
                    n = counts[k, j]
                    row = LABELS[lines[k, j]]
                    yield dict(**factor_key(a, ('all', 'all')), rule=rule, A=label,
                               pass_states=n, axis_states=size[name] if n else '',
                               axis=name if n else '', arm=row['arm'] if n else '',
                               pass_fraction=ratios[k, j])


def write_tables(destination, totals, verify):
    from itertools import islice

    signatures = {}
    for name, rows in totals.tables():
        rows = iter(rows)
        batch = list(islice(rows, 8_000))
        index = 1
        while batch:
            tail = list(islice(rows, 8_000))
            key = name if index == 1 and not tail else f'{name}-{index:03d}'
            rec = g.checked_csv(destination / (key + '.csv'), batch, verify)
            g.require(rec['bytes'] < 5 * 2**20, 'P31 summary table exceeds 5 MiB ' + key)
            signatures[key] = rec
            batch = tail
            index += 1
    return signatures


def run_one(name):
    mode, source, reference, scratch, verify = SOURCE
    if mode == 'smoke':
        arrays, origin, stats = ex.build(source, name)
        path = scratch / (name + '.npz')
        stream = BytesIO()
        np.savez_compressed(stream, **arrays)
        payload = stream.getvalue()
        if not verify and not path.exists():
            with path.open('xb') as out:
                out.write(payload)
        ex.match_file(path, g.sha(payload), len(payload))
        row = dict(source=origin, sha256=g.hashfile(path), bytes=path.stat().st_size,
                   states=len(arrays['line']), segments=len(arrays['segments']))
        signed = path.with_suffix('.json')
        save_receipt(signed, dict(**row, name=name, design=g.digest(source[1])), verify)
        row['receipt'] = g.hashfile(signed)
        receipt = dict(design=source[1], grid={name: row})
        axis = ex.read_axis(scratch, name, receipt, FIELDS)
    else:
        row = source['grid'][name]
        axis = ex.read(name, source, fields=FIELDS)
        stats = dict(zip(PANELS, axis['counts'].sum(0).tolist(), strict=True),
                     states=len(axis['joint']) * N)
        g.require(stats[PANELS[ex.FULL]] == row['states'] and len(axis['segments']) == row['segments'],
                  'P31 receipt and panel totals ' + name)
    return per_axis(name, axis, stats, reference), row


def save_receipt(path, payload, verify):
    raw = encode(payload) + b'\n'
    if not verify and not path.exists():
        with path.open('xb') as dest:
            dest.write(raw)
    g.require(path.read_bytes() == raw, 'P31 panorama receipt changed ' + str(path))


def run(workers, verify, smoke):
    global SOURCE
    g.install()
    g.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'P31 CPU tables')
    scripts = {name: g.hashfile(g.HERE / name) for name in SOURCES}
    if smoke is None:
        dest, receipt = ex.check()
        archive = dest / 'accepted.json'
        parent = g.hashfile(archive)
        g.require(g.load(archive) == receipt, 'P31 extract receipt changed during check')
        destination, receipts = PUBLISHED, RECEIPTS
        names = g.NAMES
        run_source = ('formal', receipt)
        expected = [receipt['stats'][key] for key in PANELS]
    else:
        scratch = smoke.resolve()
        g.require(Path('/tmp') in scratch.parents, 'P31 smoke path must be below /tmp')
        dest, destination, receipts = (scratch / key for key in ('extract', 'tables', 'receipt'))
        if not verify:
            dest.mkdir(parents=True, exist_ok=False)
        source = ex.authenticate(False)
        parent = g.digest(source[1])
        names = ex.EARLY
        run_source = ('smoke', source)
        expected = None
    if not verify:
        receipts.mkdir(parents=True, exist_ok=True)
    reference, baseline_receipt = baseline()
    totals = Totals()
    totals.reference = reference
    SOURCE = (*run_source, reference, dest, verify)
    try:
        with (receipts / 'run.lock').open('r' if verify else 'a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with mp.get_context('fork').Pool(workers) as pool:
                for i, (value, record) in enumerate(pool.imap(run_one, names), 1):
                    totals.add(value, record)
                    if i <= 3 or i % 25 == 0 or i == len(names):
                        print('summarized', i, len(names), value['name'], value['size'],
                              value['counts'].sum(0)[[ex.RAW, ex.FULL, -1]].tolist(), flush=True)
            observed = totals.rule_dir.sum(0)[0]
            g.require(len(totals.axes) == len(names) and (expected is None or np.array_equal(observed, expected)),
                      'P31 panorama complete coverage')
            if smoke is None:
                g.require(g.hashfile(archive) == parent and totals.axis_size['all', 'all'] * N == receipt['stats']['states'],
                          'P31 extraction source and denominators')
            g.require(scripts == {name: g.hashfile(g.HERE / name) for name in SOURCES}
                      and g.hashfile(g.scan.LOCK) == baseline_receipt['seal'], 'P31 summary inputs changed')
            signatures = write_tables(destination, totals, verify)
            payload = dict(source=parent, extraction=str(dest), source_scripts=scripts, baseline=baseline_receipt,
                axes=list(names), panels=list(PANELS), z_levels=list(g.LEVELS), directions=N,
                exact_pattern_bits_lsb_first=list(A_LABELS), nominal_quartets=len(QUARTET),
                denominators=dict(state='each axis, direction or quartet, and joint z state',
                    interval='each maximal interval with one exact four-bit pattern within a quartet',
                    three_actions_state='joint state with observations in L and both H sides across cal and test',
                    fixed='each direction or quartet and requested z, including any aliased fixed indexes',
                    matched_ST='400 crossing directions with identical axis, L, U, side and z'),
                conventions=dict(joint_z_intervals='left-open, right-closed, including the two outer intervals',
                    strict_dual_K_win='both micro TP increase, both FP do not increase, both AUROC and K AP increase above tolerance',
                    auc_ap_tolerance=g.TOL,
                    best_placements='largest passing fraction of joint z states, first axis and arm on ties',
                    counts_scope='nominal grid positions may reuse a realized policy; they are not independent samples'),
                pass_states=dict(zip(PANELS, observed.tolist(), strict=True)), tables=signatures,
                mode=run_source[0])
            save_receipt(receipts / 'accepted.json', payload, verify)
            print('accepted', verify, len(signatures), receipts / 'accepted.json', flush=True)
    finally:
        SOURCE = None


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--verify', action='store_true', help='recompute and compare published summaries')
    cli.add_argument('--smoke', type=Path, metavar='NEW_TMP_DIRECTORY',
                      help='read the three early signed axes and publish only below /tmp')
    args = cli.parse_args()
    if not 1 <= args.workers <= 3:
        cli.error('--workers must be between 1 and 3')
    run(args.workers, args.verify, args.smoke)

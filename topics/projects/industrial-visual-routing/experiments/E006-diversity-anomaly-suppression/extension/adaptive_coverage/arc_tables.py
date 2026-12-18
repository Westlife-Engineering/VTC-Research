"""P32 census of every gate state and paired coverage-suppression comparison."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
import csv
import fcntl
from io import StringIO
import multiprocessing as mp
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np

import arc_data as g
import arc_extract as ex
from common6 import encode

PANELS = g.PANEL
N, P, Z = len(g.ACTIONS), len(PANELS), len(g.LEVELS)
B = len(g.BKG)
PATTERNS = 1 << B
PANEL_BITS = np.uint32(1) << np.arange(P, dtype=np.uint32)
B_BITS = np.uint8(1) << np.arange(B, dtype=np.uint8)
MEMBERS = (np.arange(PATTERNS)[:, None] & B_BITS) != 0
LABELS = g.labels()
PALETTE = tuple((low, upper, side) for low in g.LOW for upper in g.UPPER for side in g.SIDES)
LINE = {key: i for i, key in enumerate(g.ACTIONS)}
OCTETS = np.array([[LINE[low, upper, other, side] for other in g.BKG]
                   for low, upper, side in PALETTE])
POSITIONS = len(PALETTE)
POSITION_OF = np.empty(N, np.int64)
B_OF = np.empty(N, np.uint8)
POSITION_OF[OCTETS] = np.arange(POSITIONS)[:, None]
B_OF[OCTETS] = np.arange(B, dtype=np.uint8)
CONTROLS = ('W2', 'ST', 'A5', 'D3')
MATCHES = np.array([[row[k] for k in CONTROLS] for row in LABELS])
FIELDS = ('joint', 'thresholds', 'fixed_state', 'segments', 'counts', 'runs', 'fixed', 'control',
          'histogram', *(d + '_fixed' for d in g.DS), *ex.SPLIT_FIELDS, *ex.MASK_FIELDS)
SOURCES = ('arc_tables.py', 'test_arc_tables.py', 'arc_data.py', 'arc_extract.py', 'PLAN.md',
           '../../runtime.sh', '../operations/control.py')
ARCHIVE = g.OUT / 'panorama'
LIMIT = 6 * 2**20
SOURCE = None


def action_factors(action):
    bg = action[-2:]
    return {'ZO': ('off', 'inactive'), 'FO': ('fixed_0.1', 'original_C'),
            'FR': ('fixed_0.1', 'rank_C'), 'LO': ('linear_0.2', 'original_C'),
            'LR': ('linear_0.2', 'rank_C')}.get(bg, (action, 'inactive'))


def direction_factors():
    groups = defaultdict(list)
    for i, (low, upper, other, side) in enumerate(g.ACTIONS):
        lb, lc = action_factors(low)
        ub, uc = action_factors(upper)
        bb, bc = action_factors(other)
        d = {'O': 'original_D', 'R': 'D1'}[upper[2]]
        b_side = g.SIDES[1 - g.SIDES.index(side)]
        kind = LABELS[i]['type']
        relative = other if other not in g.LOW else (
            'same' if other == low else 'enable_or_disable' if 'off' in (lb, bb) else
            'beta_only' if lc == bc else 'C_only' if lb == bb else 'beta_and_C')
        for tag in (('all', 'all'), ('L', low), ('U', upper), ('B', other), ('B_side', b_side),
                    ('B_type', kind), ('B_change_from_L', relative), ('L_beta', lb), ('L_C', lc),
                    ('U_beta', ub), ('U_C', uc), ('U_D', d), ('B_beta', bb), ('B_C', bc),
                    ('U_D_and_B_side', f'{d}/{b_side}'), ('B_and_side', f'{other}/{b_side}'),
                    ('B_change_from_L_and_side', f'{relative}/{b_side}')):
            groups[tag].append(i)
    return {tag: np.asarray(ix) for tag, ix in groups.items()}


DIRECTION_GROUPS = direction_factors()


def axis_factors(name):
    i = ex.INDEX[name]
    risk, cp, method, cut = g.SETTINGS[i]
    record = g.GRID[i // len(g.RISK)]
    tags = [('all', 'all'), ('risk', risk), ('CP', cp), ('CP_rule', method),
            ('risk_CP', f'{risk}/{cp}'), ('risk_CP_rule', f'{risk}/{cp}/{method}')]
    tags.append({'pooled': ('pooled_quantile', record['q']), 'endpoint': ('endpoint', cut),
                 'prior': ('prior_label_seen', record['source'])}[method])
    return tags


def ablation_layout():
    """Pair every eligible forward change with its exact reference direction."""
    groups = defaultdict(list)
    for line, action in enumerate(g.ACTIONS):
        low, upper, other, side = action
        candidates = [('B=L', MATCHES[line, 0])]
        if side == 'concentrated':
            candidates.append(('U_side:diffuse_to_concentrated', LABELS[line]['reverse']))
        if upper[2] == 'R':
            candidates.append((f'U_D:original_to_D1/{upper[-2:]}',
                               LINE[low, upper[:2] + 'O' + upper[3:], other, side]))
        if other == 'A5_side_3':
            candidates.append(('B_A:ST_to_A5_3', MATCHES[line, 1]))
        for slot, branch in enumerate(('L', 'U', 'B')):
            endpoint = action[slot]
            if slot == 2 and endpoint not in g.LOW:
                continue
            bg = endpoint[-2:]
            beta, c = action_factors(endpoint)
            swaps = []
            if bg in ('LO', 'LR'):
                swaps.append((f'beta:fixed_to_linear/{c}', 'F' + bg[-1]))
            if bg in ('FR', 'LR'):
                swaps.append((f'C:original_to_rank/{beta}', bg[0] + 'O'))
            if bg != 'ZO':
                swaps.append((f'beta:off_to_{bg}', 'ZO'))
            for change, old in swaps:
                altered = action[:slot] + (endpoint[:-2] + old,) + action[slot + 1:]
                candidates.append((f'{branch}_{change}', LINE[altered]))
        for kind, control in candidates:
            groups[kind].append((line, control))
    return {kind: np.asarray(pairs) for kind, pairs in groups.items()}


ABLATIONS = ablation_layout()


def bounds(segments, size, n=N, panels=P):
    line, panel, left, right = segments.astype(np.int32).T
    first = np.full((n, panels), size, np.int32)
    last = np.full((n, panels), -1, np.int32)
    longest = np.zeros((n, panels), np.int32)
    np.minimum.at(first, (line, panel), left)
    np.maximum.at(last, (line, panel), right)
    np.maximum.at(longest, (line, panel), right - left + 1)
    return first, last, longest


def gate_intervals(axis, line, panel, passed=True):
    """Yield (first_state, last_state, left_t, right_t) with t in (left_t, right_t]."""
    joint = axis['joint']
    cuts = axis['segments']
    if isinstance(panel, str):
        panel = PANELS.index(panel)
    start = 0
    for left, right in cuts[(cuts[:, 0] == line) & (cuts[:, 1] == panel), 2:]:
        left, right = int(left), int(right)
        if passed:
            yield left, right, joint[left - 1] if left else -np.inf, joint[right]
        elif start < left:
            yield start, left - 1, joint[start - 1] if start else -np.inf, joint[left - 1]
        start = right + 1
    if not passed and start < len(joint):
        yield start, len(joint) - 1, joint[start - 1] if start else -np.inf, joint[-1]


def activity(axis):
    joint = axis['joint']
    ends = []
    for side in (True, False):
        ends.append(max(axis[key][axis[mask] == side].max(initial=-np.inf)
                        for key, mask in zip(ex.SPLIT_FIELDS, ex.MASK_FIELDS, strict=True)))
    last = [int(np.searchsorted(joint, edge)) if np.isfinite(edge) else -1 for edge in ends]
    b_last = np.array([last[1 - g.SIDES.index(side)] for _, _, side in PALETTE])
    return max(0, min(last)), b_last


def pattern_events(segments, size, slots, three_last, octets=OCTETS, panels=P):
    """Reduce simultaneous B pass toggles to exact, maximal 8-bit pattern spans."""
    groups = len(octets)
    stride = size + 1
    pos_of = np.empty(octets.size, np.int64)
    bit_of = np.empty(octets.size, np.uint8)
    pos_of[octets] = np.arange(groups)[:, None]
    bit_of[octets] = B_BITS
    line, panel, first, last = segments.T
    block = panel.astype(np.int64) * groups + pos_of[line]
    edges = np.arange(panels * groups + 1, dtype=np.int64) * stride
    event = np.r_[edges, block * stride + first, block * stride + last + 1]
    toggles = np.r_[np.zeros(len(edges), dtype=np.uint8), bit_of[line], bit_of[line]]
    order = np.argsort(event, kind='stable')
    event, toggles = event[order], toggles[order]
    unique = np.r_[0, np.flatnonzero(event[1:] != event[:-1]) + 1]
    event, toggles = event[unique], np.bitwise_xor.reduceat(toggles, unique)
    keep = (toggles != 0) | (event % stride == 0)
    event, toggles = event[keep], toggles[keep]
    mode = np.bitwise_xor.accumulate(toggles)
    start = event[:-1] % stride
    keep = start < size
    stop = np.minimum(start + np.diff(event), size)[keep]
    block = (event[:-1] // stride)[keep]
    begin, active = start[keep], mode[:-1][keep]
    length = stop - begin
    three = np.maximum(0, np.minimum(stop, three_last + 1) - np.maximum(begin, 1))
    fixed = mode[np.searchsorted(event, edges[:-1, None] + slots, side='right') - 1]
    g.require((length > 0).all() and np.all(mode[event % stride == size] == 0), 'P32 pattern closure')
    return (block, begin, stop, active, length, three), fixed.reshape(panels, groups, -1)


def summarize_patterns(events, groups=POSITIONS, panels=P):
    block, _, _, active, length, three = events
    key = block * PATTERNS + active
    keys, inverse = np.unique(key, return_inverse=True)
    values = np.stack([np.bincount(inverse, weights=weight, minlength=len(keys)).astype(np.int64)
                       for weight in (length, None, three)])
    totals = np.zeros((3, panels, PATTERNS), np.int64)
    merged = keys // (groups * PATTERNS) * PATTERNS + keys % PATTERNS
    for field, value in zip(totals, values, strict=True):
        np.add.at(field.ravel(), merged, value)
    return keys, values, totals


def fixed_patterns(fixed):
    return (((fixed[OCTETS, :, None] & PANEL_BITS) != 0) * B_BITS[None, :, None, None]
            ).sum(1).transpose(2, 0, 1).astype(np.uint8)


def pass_intersections(segments, size, pairs_by_kind, n=N, panels=P):
    """Measure exact paired intersections by querying cumulative pass lengths."""
    line, panel, first, last = segments.astype(np.int64).T
    stride = size + 1
    starts = (line * panels + panel) * stride + first
    widths = last - first + 1
    cumulative = np.r_[0, np.cumsum(widths)]
    padded = np.r_[-stride, starts]
    height = np.r_[0, widths]

    def integral(x):
        at = np.searchsorted(starts, x, side='right')
        return cumulative[np.maximum(0, at - 1)] + np.minimum(x - padded[at], height[at])

    for kind, pairs in pairs_by_kind.items():
        target = np.full(n, -1, dtype=np.int64)
        target[pairs[:, 0]] = np.arange(len(pairs))
        loc = target[line]
        use = loc >= 0
        ix = loc[use]
        slot = panel[use]
        key = (pairs[ix, 1] * panels + slot) * stride
        weight = integral(key + last[use] + 1) - integral(key + first[use])
        both = np.bincount(ix * panels + slot, weights=weight, minlength=len(pairs) * panels)
        yield kind, both.astype(np.int64).reshape(len(pairs), panels)


def rule_stats(axis, first, last, longest):
    size = len(axis['joint'])
    counts, runs = (axis[field].astype(np.int64) for field in ('counts', 'runs'))
    fixed = ((axis['fixed'][:, :, None] & PANEL_BITS) != 0).astype(np.int64)
    low, high = first == 0, last == size - 1
    fail = runs + 1 - low - high
    return np.concatenate((np.stack((counts, runs, size - counts, fail, counts > 0, counts == 0,
                                     counts == size, longest, low, high), axis=1), fixed), axis=1)


METRICS = ('micro_tp', 'fp', 'auc', 'micro05', 'rounded_auc', 'rounded_micro05')
FEATURES = tuple(d + '_' + name for d in (g.V, g.M) for name in METRICS) + (g.K + '_ap', g.K + '_rounded_ap')
WINS = ('VisA_raw_win', 'MVTec_raw_win', 'KSDD2_raw_AP_win', 'raw_dual_K_win',
        'rounded_AUC_AP_dual_K_win', 'raw_equal_5pct_micro_both_win', 'rounded_equal_5pct_micro_both_win')


def quality_values(axis):
    fields = (*ex.COUNTS, *ex.RANKS)
    values = np.concatenate((*[axis[d + '_fixed'][..., [fields.index(key) for key in METRICS]]
                               for d in (g.V, g.M)],
                             axis[g.K + '_fixed'][..., [fields.index('ap'), fields.index('rounded_ap')]]), axis=-1)
    g.require(values.shape == (N, Z, len(FEATURES)) and np.isfinite(values).all(), 'P32 fixed quality')
    return values


def quality_against(values, reference):
    delta = values - reference
    va = (delta[..., 0] > 0) & (delta[..., 1] <= 0) & (delta[..., 2] >= -g.TOL)
    mv = (delta[..., 6] > 0) & (delta[..., 7] <= 0) & (delta[..., 8] >= -g.TOL)
    ks = delta[..., 12] > g.TOL
    merged = ((delta[..., 0] > 0) & (delta[..., 1] <= 0) & (delta[..., 4] >= -g.TOL)
              & (delta[..., 6] > 0) & (delta[..., 7] <= 0) & (delta[..., 10] >= -g.TOL)
              & (delta[..., 13] > g.TOL))
    iso = (delta[..., 3] > g.TOL) & (delta[..., 9] > g.TOL)
    iso_rounded = (delta[..., 5] > g.TOL) & (delta[..., 11] > g.TOL)
    return delta, np.stack((va, mv, ks, va & mv & ks, merged, iso, iso_rounded), axis=-1)


def pair_stats(candidate, control, both):
    return np.stack((both, candidate - both, control - both), axis=-1)


def per_axis(name, axis, record):
    joint, slots, segments = (axis[key] for key in ('joint', 'fixed_state', 'segments'))
    size = len(joint)
    g.require(size == 16400 and np.array_equal(axis['thresholds'], g.LEVELS)
              and np.array_equal(slots, np.searchsorted(joint, g.LEVELS)), 'P32 exact risk grid ' + name)
    counts = axis['counts']
    stats = dict(zip(PANELS, counts.sum(0).tolist(), strict=True), states=N * size)
    g.require(record['states'] == stats[PANELS[ex.FULL]] and record['segments'] == len(segments)
              and np.all(axis['histogram'].sum(1) == size)
              and np.array_equal(axis['histogram'][:, -1], counts[:, ex.RAW])
              and np.array_equal(axis['control'].sum(1), axis['histogram'] @ np.arange(len(g.REF) + 1)),
              'P32 axis receipt and full-control totals ' + name)
    ex.verify_segments(segments, counts, axis['runs'], axis['fixed'], {'joint': joint, 'fixed': slots}, N, stats)
    first, last, longest = bounds(segments, size)
    rules = rule_stats(axis, first, last, longest)
    three_last, b_last = activity(axis)
    events, fixed_mode = pattern_events(segments, size, slots, three_last)
    block, _, stop, active, _, _ = events
    g.require(np.array_equal(fixed_mode, fixed_patterns(axis['fixed']))
              and not np.any((stop - 1 > b_last[block % POSITIONS]) & ~np.isin(active, (0, PATTERNS - 1))),
              'P32 B inactive or fixed projection ' + name)
    keys, pattern_values, pattern_axis = summarize_patterns(events)
    cross = np.zeros((P, POSITIONS, PATTERNS), dtype=np.int64)
    cross.ravel()[keys] = pattern_values[0]
    g.require(np.all(cross.sum(-1) == size)
              and np.array_equal(cross @ MEMBERS, counts[OCTETS].transpose(2, 0, 1))
              and np.all(pattern_axis[2].sum(-1) == POSITIONS * three_last),
              'P32 exact-pattern denominators and marginals ' + name)
    w2_B = B_OF[MATCHES[OCTETS[:, 0], 0]]
    together = MEMBERS[None] & MEMBERS[:, w2_B].T[:, :, None]
    same = np.empty((N, P), np.int64)
    same[OCTETS] = (cross.transpose(1, 0, 2) @ together).transpose(0, 2, 1)
    del cross
    values = quality_values(axis)
    delta, wins = quality_against(values[:, None], values[MATCHES])
    active_fixed = slots <= b_last[POSITION_OF, None]
    g.require(not np.any(delta * ~active_fixed[:, None, :, None]), 'P32 B inactive fixed quality ' + name)
    fixed = rules[:, 10:].transpose(0, 2, 1)
    compare = {}
    ablation_quality = {}
    w2 = None
    for kind, both in pass_intersections(segments, size, ABLATIONS):
        candidate, control = ABLATIONS[kind].T
        items = pair_stats(counts[candidate].astype(np.int32), counts[control].astype(np.int32), both)
        both_fixed = fixed[candidate] & fixed[control]
        fixed_items = pair_stats(fixed[candidate], fixed[control], both_fixed)
        g.require(np.all(items >= 0) and np.all(items.sum(-1) <= size), 'P32 paired state counts')
        if kind == 'B=L':
            g.require(np.array_equal(both, same), 'P32 B=L independent intersection ' + name)
            w2 = items, fixed_items
        else:
            d, w = quality_against(values[candidate], values[control])
            for side in g.SIDES:
                take = np.asarray([g.ACTIONS[i][3] == side for i in candidate])
                if take.any():
                    compare[kind, side] = (int(take.sum()), items[take].sum(0), fixed_items[take].sum(0))
                    ablation_quality[kind, side] = (d[take].sum(0), w[take].sum(0))
    g.require(w2 is not None, 'P32 same-L control')
    return dict(name=name, joint=joint, fixed_state=slots, rules=rules, bounds=(first, last, longest),
                three_last=three_last, b_last=b_last, pattern_keys=keys, pattern_values=pattern_values,
                pattern_axis=pattern_axis, fixed_mode=fixed_mode, ablation=compare,
                ablation_quality=ablation_quality, quality=(delta, wins), w2=w2,
                controls=axis['control'], histogram=axis['histogram'],
                concentrations=[int(axis[key].sum()) for key in ex.MASK_FIELDS])


RULE_FIELDS = ('pass_states', 'pass_intervals', 'fail_states', 'fail_intervals', 'ever_pass',
               'never_pass', 'always_pass', 'sum_longest_pass_states', 'pass_all_high', 'pass_all_low',
               *(f'pass_t_{z:g}' for z in g.LEVELS))


def packed(values):
    return '|'.join(map(str, values))


def rule_rows(where, values, opportunities, size):
    for j, panel in enumerate(PANELS):
        row = dict(zip(RULE_FIELDS, values[:, j], strict=True))
        row['pass_state_fraction'] = format(row['pass_states'] / size, '.12g')
        yield dict(**where, panel=panel, axis_direction_pairs=opportunities, state_opportunities=size, **row)


def pair_rows(where, values, fixed, opportunities, size):
    for j, panel in enumerate(PANELS):
        shared, gained, lost = values[j]
        yield dict(**where, panel=panel, axis_pairs=opportunities, state_opportunities=size,
                   both_pass=shared, candidate_only=gained, control_only=lost,
                   neither=size - shared - gained - lost, fixed_both=packed(fixed[j, :, 0]),
                   fixed_candidate_only=packed(fixed[j, :, 1]), fixed_control_only=packed(fixed[j, :, 2]))


def quality_rows(where, delta, wins, n):
    for i, threshold in enumerate(g.LEVELS):
        yield dict(**where, t=threshold, pairs=n,
                   **{'mean_delta_' + k: format(q / n, '.12g') for k, q in zip(FEATURES, delta[i], strict=True)},
                   **dict(zip(WINS, wins[i], strict=True)))


def sparse(counts):
    return '|'.join(f'{i:02x}:{counts[i]}' for i in np.flatnonzero(counts))


def pattern_rows(where, hist, fixed, fixed_three):
    for i, panel in enumerate(PANELS):
        states, spans, three = hist[:, i]
        yield dict(**where, panel=panel, state_opportunities=states.sum(), any_B_pass=states[1:].sum(),
                   every_B_pass=states[-1], no_B_pass=states[0], exact_pattern_intervals=spans.sum(),
                   all_three_active_states=three.sum(), state_patterns=sparse(states), interval_patterns=sparse(spans),
                   three_active_patterns=sparse(three),
                   **{f't_{z:g}_patterns': sparse(fixed[i, k]) for k, z in enumerate(g.LEVELS)},
                   **{f't_{z:g}_three_active_patterns': sparse(fixed_three[i, k]) for k, z in enumerate(g.LEVELS)})


def configuration_rows(item):
    first, last, longest = item['bounds']
    rules = item['rules']
    size = len(item['joint'])
    fixed = rules[:, 10:].transpose(0, 2, 1) @ (1 << np.arange(Z))
    for i in range(N):
        yield dict(axis=item['name'], line=i, pass_states=packed(rules[i, 0]),
                   pass_intervals=packed(rules[i, 1]), fail_intervals=packed(rules[i, 3]),
                   first_last_pass='|'.join(f'{a}:{b}' if a < size else ''
                                            for a, b in zip(first[i], last[i], strict=True)),
                   longest_pass_states=packed(longest[i]), fixed_pass_hex='|'.join(format(v, 'x') for v in fixed[i]))


def baseline_rows(where, wins, histogram, size, n):
    return dict(**where, axis_direction_pairs=n, state_opportunities=size,
                wins_by_control=packed(wins), states_by_control_win_count=packed(histogram))


class CsvShards:
    """Write normalized CSV tables, splitting before the next row crosses the byte limit."""

    def __init__(self, directory, table, signatures, limit=LIMIT):
        self.directory = directory
        self.table = table
        self.signatures = signatures
        self.limit = limit
        self.index = 0
        self.fields = self.header = self.out = self.path = None
        self.bytes = self.rows = 0
        self.buffer = StringIO(newline='')
        self.writer = csv.writer(self.buffer, lineterminator='\n')

    def line(self, values):
        self.buffer.seek(0)
        self.buffer.truncate(0)
        self.writer.writerow(values)
        return self.buffer.getvalue().encode('utf-8')

    def add(self, rows):
        for row in rows:
            if self.fields is None:
                self.fields = tuple(row)
                self.header = self.line(self.fields)
            g.require(tuple(row) == self.fields, 'P32 changed table schema ' + self.table)
            data = self.line(row.values())
            g.require(len(data) + len(self.header) <= self.limit, 'P32 row exceeds table byte limit')
            if self.out is None or self.bytes + len(data) > self.limit:
                self.close()
                self.index += 1
                self.path = self.directory / f'{self.table}-{self.index:03d}.csv'
                self.out = self.path.open('xb')
                self.out.write(self.header)
                self.rows, self.bytes = 0, len(self.header)
            self.out.write(data)
            self.rows += 1
            self.bytes += len(data)

    def close(self):
        if self.out is not None:
            self.out.close()
            self.out = None
            self.signatures[self.path.name] = dict(table=self.table, sha256=g.hashfile(self.path),
                                                   bytes=self.bytes, rows=self.rows)


class Totals:
    def __init__(self, scratch):
        self.scratch = scratch
        self.signatures = {}
        self.writers = {}
        self.seen = []
        self.size = defaultdict(int)
        self.axis_n = defaultdict(int)
        self.rule_dir = np.zeros((N, len(RULE_FIELDS), P), np.int64)
        self.pair_dir = np.zeros((N, P, 3), np.int64)
        self.pair_fixed_dir = np.zeros((N, P, Z, 3), np.int64)
        self.quality_dir = np.zeros((N, len(CONTROLS), Z, len(FEATURES)))
        self.quality_win_dir = np.zeros((N, len(CONTROLS), Z, len(WINS)), np.int64)
        self.control_dir = np.zeros((N, len(g.REF)), np.int64)
        self.hist_dir = np.zeros((N, len(g.REF) + 1), np.int64)
        self.rules = {}
        self.paired = {}
        self.ablation = {}
        self.quality = {}
        self.risk_axes = {}
        self.fixed_position = np.zeros((P, POSITIONS, Z, PATTERNS), np.int32)
        self.fixed_three_position = np.zeros_like(self.fixed_position)
        self.pattern_position = np.zeros((3, P, POSITIONS, PATTERNS), np.int64)

    def add(self, table, rows):
        if table not in self.writers:
            self.writers[table] = CsvShards(self.scratch, table, self.signatures)
        self.writers[table].add(rows)

    @staticmethod
    def collect(dest, key, *items):
        if key in dest:
            for total, updated in zip(dest[key], items, strict=True):
                total += updated
        else:
            dest[key] = tuple(np.array(item, copy=True) for item in items)

    def axis(self, item, record):
        name = item['name']
        i = ex.INDEX[name]
        risk, cp, method, cut = g.SETTINGS[i]
        spec = g.GRID[i // len(g.RISK)]
        joint = item['joint']
        size = len(joint)
        slots = item['fixed_state']
        self.seen.append(name)
        if risk in self.risk_axes:
            g.require(np.array_equal(self.risk_axes[risk], joint), 'P32 shared MS risk intervals')
        else:
            self.risk_axes[risk] = joint.copy()
        self.add('axes', [dict(axis=name, risk=risk, CP=cp, CP_rule=method, CP_cut=cut,
                              normal_quantile=spec['q'], prior_label_seen=spec['source'], states=size,
                              source_archive=record.get('sha256', ''), source_receipt=record['receipt'],
                              all_three_active_last_state=item['three_last'],
                              B_concentrated_last_state=int(item['b_last'][1]),
                              B_diffuse_last_state=int(item['b_last'][0]),
                              **{f'concentrated_{key}': x for key, x in
                                 zip(ex.SPLIT_FIELDS, item['concentrations'], strict=True)},
                              **{f'state_t_{z:g}': x for z, x in zip(g.LEVELS, slots, strict=True)})])
        self.add('configurations', configuration_rows(item))
        control, histogram = item['controls'], item['histogram']
        self.control_dir += control
        self.hist_dir += histogram
        self.add('control_axes', [baseline_rows(dict(axis=name), control.sum(0), histogram.sum(0), size * N, N)])

        rules = item['rules']
        self.rule_dir += rules
        self.add('axis_rules', rule_rows(dict(axis=name), rules.sum(0), N, N * size))
        pair, fixed_pair = item['w2']
        self.pair_dir += pair
        self.pair_fixed_dir += fixed_pair
        self.add('axis_B_vs_L', pair_rows(dict(axis=name), pair.sum(0), fixed_pair.sum(0), N, N * size))

        delta, wins = item['quality']
        self.quality_dir += delta
        self.quality_win_dir += wins
        axis_delta, axis_wins = delta.sum(0), wins.sum(0)
        for j, matched in enumerate(CONTROLS):
            self.add('axis_fixed_quality', quality_rows(dict(axis=name, comparator=matched),
                                                        axis_delta[j], axis_wins[j], N))

        active = (slots >= 1) & (slots <= item['three_last'])
        mode = item['fixed_mode']
        j, k, z = np.ogrid[:P, :POSITIONS, :Z]
        self.fixed_position[j, k, z, mode] += 1
        self.fixed_three_position[j, k, z, mode] += active
        indices = item['pattern_keys']
        for field, values in zip(self.pattern_position, item['pattern_values'], strict=True):
            field.ravel()[indices] += values
        loc = (np.arange(P * Z).reshape(P, 1, Z) * PATTERNS + mode)
        f = np.bincount(loc.ravel(), minlength=P * Z * PATTERNS).reshape(P, Z, PATTERNS)
        self.add('axis_B_patterns', pattern_rows(dict(axis=name), item['pattern_axis'], f, f * active[None, :, None]))

        summaries = {tag: (rules[ix].sum(0), pair[ix].sum(0), fixed_pair[ix].sum(0),
                           delta[ix].sum(0), wins[ix].sum(0)) for tag, ix in DIRECTION_GROUPS.items()}
        for a in axis_factors(name):
            self.size[a] += size
            self.axis_n[a] += 1
            for d, (totals, state, fixed, local_delta, local_wins) in summaries.items():
                if d == ('all', 'all') or a[0] in ('all', 'risk', 'CP', 'CP_rule', 'risk_CP'):
                    self.collect(self.rules, (a, d), totals)
                if d == ('all', 'all') or a[0] in ('all', 'risk', 'CP_rule'):
                    self.collect(self.paired, (a, d), state, fixed)
                if d == ('all', 'all') or a[0] == 'all':
                    self.collect(self.quality, (a, d), local_delta, local_wins)
            if a[0] in ('all', 'risk', 'CP', 'CP_rule', 'risk_CP_rule'):
                for effect, (n, paired, fixed) in item['ablation'].items():
                    self.collect(self.ablation, (a, *effect), n, paired, fixed, *item['ablation_quality'][effect])

    def finish(self):
        total_size = self.size['all', 'all']
        axes = len(self.seen)
        for risk, joint in self.risk_axes.items():
            left = np.r_[-np.inf, joint[:-1]]
            self.add('risk_states', (dict(risk=risk, state=i, t_left_open=a, t_right_closed=b)
                                     for i, (a, b) in enumerate(zip(left, joint, strict=True))))
        self.add('directions', LABELS)
        self.add('control_directions', (baseline_rows(dict(line=i), wins, hist, total_size, axes)
                                        for i, (wins, hist) in enumerate(zip(self.control_dir, self.hist_dir, strict=True))))
        for i in range(N):
            self.add('direction_rules', rule_rows(dict(line=i), self.rule_dir[i], axes, total_size))
            where = dict(line=i, W2_line=LABELS[i]['W2'])
            self.add('direction_B_vs_L', pair_rows(where, self.pair_dir[i], self.pair_fixed_dir[i], axes, total_size))
            for j, matched in enumerate(CONTROLS):
                where = dict(line=i, comparator=matched, control_line=MATCHES[i, j])
                self.add('direction_fixed_quality', quality_rows(where, self.quality_dir[i, j],
                                                                 self.quality_win_dir[i, j], axes))
        for k, (low, upper, side) in enumerate(PALETTE):
            where = dict(position=k, low=low, upper=upper, U_side=side,
                         W2_B=g.BKG[int(B_OF[MATCHES[OCTETS[k, 0], 0]])])
            self.add('position_B_patterns', pattern_rows(where, self.pattern_position[:, :, k],
                                                         self.fixed_position[:, k], self.fixed_three_position[:, k]))
        for (a, d), (values,) in self.rules.items():
            n = len(DIRECTION_GROUPS[d])
            self.add('rule_factors', rule_rows(factor_tags(a, d), values, n * self.axis_n[a], n * self.size[a]))
        for (a, d), (state, fixed) in self.paired.items():
            n = len(DIRECTION_GROUPS[d])
            self.add('B_vs_L_factors', pair_rows(factor_tags(a, d), state, fixed, n * self.axis_n[a], n * self.size[a]))
        for (a, d), (delta, wins) in self.quality.items():
            n = len(DIRECTION_GROUPS[d]) * self.axis_n[a]
            for j, matched in enumerate(CONTROLS):
                self.add('fixed_quality_factors', quality_rows(dict(**factor_tags(a, d), comparator=matched),
                                                               delta[j], wins[j], n))
        for (a, kind, side), (n, state, fixed, delta, wins) in self.ablation.items():
            where = dict(axis_factor=a[0], axis_group=a[1], ablation=kind, candidate_U_side=side)
            self.add('ablations', pair_rows(where, state, fixed, int(n), int(n) * self.size[a] // self.axis_n[a]))
            self.add('ablation_fixed_quality', quality_rows(where, delta, wins, int(n)))
        for writer in self.writers.values():
            writer.close()


def factor_tags(a, d):
    return dict(axis_factor=a[0], axis_group=a[1], direction_factor=d[0], direction_group=d[1])


def read_signed_scan(source, name):
    """Smoke only. Read the needed fields of existing signed shards without running extraction."""
    folder, rec, proof, axis, _ = ex.signal_source(source, name)
    keys = ('segments', 'counts', 'runs', 'fixed', 'control', 'histogram', *(d + '_fixed' for d in g.DS))
    parts = []
    for first, stop in g.CHUNKS:
        path, entry = ex.piece_receipt(folder, rec, first, stop)
        with np.load(path, allow_pickle=False) as archive:
            g.require(set(archive.files) == set(ex.ARCHIVE_FIELDS), 'P32 smoke source fields')
            part = {key: archive[key] for key in keys}
        ex.verify_segments(part['segments'], part['counts'], part['runs'], part['fixed'], axis, stop - first,
                           entry['stats'])
        part['segments'][:, 0] += first
        parts.append(part)
    selected = {key: np.concatenate([p[key] for p in parts]) for key in keys}
    g.require(all(selected['counts'][:, j].sum() == rec['stats'][key] for j, key in enumerate(PANELS)),
              'P32 smoke source signal totals')
    selected.update({key: axis[key] for key in ('joint', 'thresholds', *ex.SPLIT_FIELDS, *ex.MASK_FIELDS)})
    selected['fixed_state'] = axis['fixed']
    return selected, dict(receipt=proof, states=rec['stats'][PANELS[ex.FULL]], segments=len(selected['segments']))


def worker(name):
    formal, source = SOURCE
    start = time.monotonic()
    if formal:
        record = source['grid'][name]
        axis = ex.read(name, source, fields=FIELDS)
    else:
        axis, record = read_signed_scan(source, name)
    result = per_axis(name, axis, record)
    return result, record, round(time.monotonic() - start, 2)


def check_files(directory, tables):
    actual = {p.name for p in directory.glob('*.csv')}
    g.require(actual == set(tables), 'P32 panorama CSV coverage')
    for key, rec in tables.items():
        ex.match_file(directory / key, rec['sha256'], rec['bytes'])


def publish(scratch, dest, payload, verify):
    raw = encode(payload) + b'\n'
    receipt = dest / 'accepted.json'
    if verify or receipt.exists():
        g.require(receipt.read_bytes() == raw, 'P32 panorama receipt changed')
        check_files(dest, payload['tables'])
        return
    dest.mkdir(exist_ok=True)
    g.require({p.name for p in dest.glob('*.csv')} <= set(payload['tables']), 'P32 unexpected panorama tables')
    for key, rec in payload['tables'].items():
        path = dest / key
        if not path.exists():
            with path.open('xb') as out:
                try:
                    with (scratch / key).open('rb') as source:
                        shutil.copyfileobj(source, out)
                except BaseException:
                    path.unlink()
                    raise
        ex.match_file(path, rec['sha256'], rec['bytes'])
    with receipt.open('xb') as out:
        out.write(raw)


def run(workers, verify, smoke):
    global SOURCE
    g.install()
    g.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'P32 CPU tables')
    scripts = {key: g.hashfile(g.HERE / key) for key in SOURCES}
    formal = smoke is None
    if formal:
        directory, source = ex.check()
        archive = directory / 'accepted.json'
        parent = g.hashfile(archive)
        g.require(g.load(archive) == source, 'P32 extract receipt changed during check')
        names = g.NAMES
    else:
        source = ex.authenticate(False)
        directory = source[0]
        parent = g.digest(source[1])
        names = smoke
    with TemporaryDirectory(prefix='p32-tables-', dir='/tmp') as scratch, ExitStack() as lock:
        scratch = Path(scratch)
        if formal:
            fd = os.open(ARCHIVE.parent, os.O_RDONLY)
            lock.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        totals = Totals(scratch)
        SOURCE = formal, source
        try:
            with mp.get_context('fork').Pool(min(workers, len(names))) as pool:
                for i, (item, record, elapsed) in enumerate(pool.imap(worker, names), 1):
                    totals.axis(item, record)
                    if i <= 3 or i % 25 == 0 or i == len(names):
                        print('summarized', i, len(names), item['name'], record['states'], elapsed, flush=True)
        finally:
            SOURCE = None
        g.require(totals.seen == list(names), 'P32 panorama axis coverage')
        states = totals.size['all', 'all'] * N
        passed = dict(zip(PANELS, totals.rule_dir[:, 0].sum(0).tolist(), strict=True))
        if formal:
            g.require(passed == {p: source['stats'][p] for p in PANELS} and states == source['stats']['states']
                      and g.hashfile(archive) == parent, 'P32 panorama extraction scope and counters')
        totals.finish()
        rows = defaultdict(int)
        for rec in totals.signatures.values():
            rows[rec['table']] += rec['rows']
        g.require(rows['configurations'] == len(names) * N and rows['axis_rules'] == len(names) * P
                  and rows['axis_B_patterns'] == len(names) * P and rows['axis_B_vs_L'] == len(names) * P
                  and rows['axis_fixed_quality'] == len(names) * len(CONTROLS) * Z
                  and rows['risk_states'] == len(totals.risk_axes) * 16400,
                  'P32 panorama complete table coverage')
        g.require(scripts == {key: g.hashfile(g.HERE / key) for key in SOURCES}, 'P32 summary code changed')
        payload = dict(source=parent, source_directory=str(directory), sources=scripts, axes=list(names),
                       panels=list(PANELS), directions=N, positions=POSITIONS, state_opportunities=states,
                       pass_states=passed, fixed_thresholds=list(g.LEVELS), controls=list(g.REF),
                       B_pattern_bits_lsb_first=list(g.BKG), tables=totals.signatures, table_rows=dict(rows),
                       conventions=dict(
                           configurations='one axis and line per row; pipe-separated vectors in panels order; '
                           'first_last_pass entries are first:last inclusive state indexes, empty if never passing; '
                           'failed states = axis states minus pass_states; fixed_pass_hex bit i is fixed_thresholds[i]',
                           gate_intervals='exact maximal passing runs are the authenticated extraction segments; '
                           'failure runs are their complement; gate_intervals(axis,line,panel,passed=False) gives '
                           'every failed run; join risk_states for left-open, right-closed risk thresholds',
                           endpoints='state 0 sends all to H and state n-1 sends all to L; CP=0 and CP=2 '
                           'send every H image to the concentrated and diffuse sides respectively',
                           B_patterns='hex mask:count, pipe separated; continuous state counts sum positions times '
                           'risk states; intervals are maximal equal-mask runs within each position and axis; '
                           'position fixes L, U and U_side and each mask compares all eight B at the same t and u',
                           all_three_active='at least one calibration or test observation in L and both H branches',
                           B_vs_L='candidate uses its own B, control substitutes B=L at identical L, U, side, t, u; '
                           'keep self-pairs; fixed vectors follow fixed_thresholds',
                           ablations='candidate changes only the named arm property; suffix gives the fixed C, beta, '
                           'or beta/C background; off_to_* activates the named beta/C background; B_A is ST to '
                           '3x3 A; the side comparison swaps U and B',
                           fixed_quality='means of per-point candidate minus matched reference; raw main-library '
                           'win requires higher micro TP, no increase in FP and AUROC no lower within tolerance; '
                           'joint win also requires greater KSDD2 AP; rounded columns are 1/8 resolution; '
                           'equal-5pct fields use the matched FPR recall estimates',
                           controls='wins by full 24-control order; histogram buckets 0 through 24; '
                           'nominal configurations can repeat one realized policy',
                           auc_ap_tolerance=g.TOL))
        if formal:
            publish(scratch, ARCHIVE, payload, verify)
            print('accepted', verify, len(totals.signatures), ARCHIVE / 'accepted.json', flush=True)
        else:
            check_files(scratch, totals.signatures)
            print('smoke passed', len(names), len(totals.signatures), states, passed, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--workers', type=int, default=4)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true', help='recompute and verify every published CSV and the receipt')
    mode.add_argument('--smoke', nargs='+', metavar='ACNNNN', help='read up to three completed signed scan axes in /tmp')
    args = cli.parse_args()
    if not 1 <= args.workers <= 32:
        cli.error('--workers must be between 1 and 32')
    if args.smoke and (len(set(args.smoke)) != len(args.smoke) or len(args.smoke) > 3
                       or any(name not in ex.INDEX for name in args.smoke)):
        cli.error('provide one to three unique P32 signal names from AC0001 through AC0912')
    run(args.workers, args.verify, args.smoke)

"""Separate the P49 low-action calibration and test effects on identical gates."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import os

import numpy as np

from common6 import digest, hashfile, load, require

HERE = Path(__file__).resolve().parent
STAGE = 'P49'
ARMS = ('reference', 'calibration', 'test', 'both')
PANELS = ('raw24', 'complete24', 'strong24', 'original30', 'majority24', 'majority30')
CONTRASTS = ('calibration', 'test', 'both', 'interaction')
DATASETS = ('VisA', 'MVTec', 'KSDD2')
WINDOWS = (
    ('TM0177', ('TM0177',), 1.298, 1.301),
    ('TM0133_TM0148', ('TM0133', 'TM0148'), 1.255, 1.265),
)
CUTS = (.435, .435696935861624, .44)
RAW24 = np.uint64(2**24 - 1)
HALF = 1000
EPSILON = 1e-14


def quartets(u):
    """Return the four signed lines, with U and B fixed within each quartet."""
    background = 'A5_side_3'
    require(u.BACKGROUNDS[0] == background and
            u.LOW_REFERENCE == 'X_RO_2_LR' and
            tuple(u.REPLACEMENTS) == tuple('X_RO_2_' + tag for tag in ('ZO', 'FO', 'FR', 'LO')) and
            tuple(u.UPPER) == ('X_OO_8_FR', 'X_OO_8_FO'), 'P49 factorial inventory')
    for replacement in u.REPLACEMENTS:
        for upper in u.UPPER:
            low = (u.LOW_REFERENCE, replacement + '@cal', replacement + '@test', replacement)
            lines = tuple(u.TRIPLES.index((name, upper, background)) for name in low)
            require(lines[0] in u.DEPLOYABLE_LINES and lines[3] in u.DEPLOYABLE_LINES and
                    all(line in u.DIAGNOSTIC_LINES for line in lines[1:3]), 'P49 arm scopes')
            require(tuple((u.score_arm(name, 'cal'), u.score_arm(name, 'test')) for name in low) ==
                    ((low[0], low[0]), (replacement, low[0]),
                     (low[0], replacement), (replacement, replacement)), 'P49 intervention identities')
            yield replacement, upper, lines


def count_support(flags):
    """Keep the 16 exact membership patterns in the fixed arm order."""
    require(flags.ndim == 2 and flags.shape[1] == len(ARMS) and flags.dtype == bool, 'four support arms')
    codes = flags @ np.array([1, 2, 4, 8], dtype=np.uint8)
    return np.bincount(codes, minlength=16)


def support_columns(patterns):
    out = {}
    codes = np.arange(16)
    for panel, counts in zip(PANELS, patterns, strict=True):
        out[panel + '_intersection'] = int(counts[-1])
        out[panel + '_union'] = int(counts[1:].sum())
        for arm, bit in zip(ARMS, (1, 2, 4, 8), strict=True):
            out[panel + '_' + arm] = int(counts[(codes & bit) != 0].sum())
            out[panel + '_only_' + arm] = int(counts[bit])
    return out


@dataclass(frozen=True)
class Cell:
    risk: int
    mask: int
    states: np.ndarray
    ids: np.ndarray
    flags: tuple

    def common(self):
        return self.ids[self.flags[1].all(axis=1)]

    def support(self):
        return np.stack([count_support(flags) for flags in self.flags])


def cell(view, risk, mask, states, lines):
    """Expand native decisions on the requested states and join signed full positions."""
    study = view.study
    row = study.rows[risk]
    offsets = ((mask * study.l + np.asarray(lines, dtype=np.int64)) * study.s)
    coordinates = offsets + states[:, None]
    index = np.searchsorted(row['change'], coordinates, side='right') - 1
    raw = (row['decisions'][index] & RAW24) == RAW24
    conditions = row['conditions'][index]
    complete = (conditions & 128) != 0
    strong = (conditions & 512) != 0
    require(np.all(~complete | raw) and np.all(~strong | complete), 'nested P49 native support')
    keys = coordinates[complete] + risk * study.w * study.l * study.s
    positions = np.searchsorted(view.ranges, keys)
    require(np.all(positions < len(view.ranges)) and np.array_equal(view.ranges[positions], keys)
            and np.array_equal(view.strong[positions], strong[complete]), 'native-to-signed position join')
    ids = np.full(complete.shape, -1, dtype=np.int32)
    ids[complete] = positions
    original30, majority24, majority30 = (np.zeros_like(complete) for _ in range(3))
    original30[complete] = view.observed[positions]
    majority24[complete] = view.pop.weak[positions] > HALF
    majority30[complete] = view.strict[positions]
    require(np.all(~majority30 | (majority24 & original30)), 'nested 30-way support')
    return Cell(risk, mask, states, ids, (raw, complete, strong, original30, majority24, majority30))


def check_native_counts(study, sample, lines, patterns):
    native = study.raw[sample.risk, sample.mask, list(lines)]
    summary = support_columns(patterns)
    for panel, index in (('raw24', 'raw'), ('complete24', 'spare_iso_omit'), ('strong24', 'drop_both')):
        counts = [summary[panel + '_' + arm] for arm in ARMS]
        require(np.array_equal(counts, native[:, study.u.FIELDS.index(index)]), 'per-arm signed native counts')
    require(np.all(patterns.sum(axis=1) == len(sample.states)), 'state support coverage')


def difference(values):
    """One delta per state for each contrast of the four arms."""
    reference, cal, test, both = np.asarray(values, dtype=np.float64).T
    return (cal - reference, test - reference, both - reference, (both - test) - (cal - reference))


def distribution(values, tolerance):
    require(np.isfinite(values).all(), 'finite paired effects')
    positive = int((values > tolerance).sum())
    negative = int((values < -tolerance).sum())
    n = len(values)
    return dict(positions=n, positive=positive, negative=negative, tied=n - positive - negative,
                median=float(np.median(values)) if n else '',
                mean=float(values.mean()) if n else '')


def metrics(view):
    for d in DATASETS[:2]:
        for name, k, units in (('micro', 0, 'detections'), ('fp', 1, 'false_alarms'), ('macro_AUROC', 7, 'score')):
            yield d, name, units, view.study.metric[d][:, k]
    yield 'KSDD2', 'AP', 'score', view.study.metric['KSDD2'][:, 8]
    for panel, rates, weak in (('joint24', view.pop.rates, view.pop.weak),
                               ('joint30', view.rates, view.weak)):
        for j, dataset in enumerate(DATASETS):
            yield dataset, panel, 'draws_of_2000', rates[:, j]
        yield 'minimum', panel, 'draws_of_2000', weak


def effects(view, matched, label):
    for dataset, metric, units, values in metrics(view):
        tolerance = EPSILON if units == 'score' else 0
        samples = values[matched]
        deltas = difference(samples)
        if units == 'score':
            require(np.all(np.abs(deltas[0]) <= EPSILON) and
                    np.all(np.abs(samples[:, 3] - samples[:, 2]) <= EPSILON),
                    'unchanged test ranks under calibration intervention')
        for name, delta in zip(CONTRASTS, deltas, strict=True):
            yield dict(**label, dataset=dataset, metric=metric, units=units, contrast=name,
                       **distribution(delta, tolerance))


def bottlenecks(view, matched, label):
    """Track all least-retaining libraries, including ties, before and after intervention."""
    for panel, rates in (('joint24', view.pop.rates), ('joint30', view.rates)):
        counts = rates[matched]
        codes = (counts == counts.min(axis=2, keepdims=True)) @ np.array([1, 2, 4])
        for j, arm in enumerate(ARMS[1:], start=1):
            shifts = Counter(zip(codes[:, 0], codes[:, j], strict=True))
            if not shifts:
                shifts[(0, 0)] = 0
            for (before, after), n in sorted(shifts.items()):
                yield dict(**label, panel=panel, arm=arm,
                           reference_minimum=dataset_set(before), candidate_minimum=dataset_set(after),
                           positions=n)


def dataset_set(mask):
    return '+'.join(d for j, d in enumerate(DATASETS) if mask & (1 << j))


def state_bounds(axis, lo, hi):
    first, last = np.searchsorted(axis, (lo, hi), side='left')
    require(0 <= first <= last < len(axis), 'P49 closed window intersects signed states')
    return slice(first, last + 1)


def cut_name(cut):
    return 'all' if cut is None else cut


def arm_window(view, ids, flags):
    """Report point counts and one same-draw intersection over a completely covered window."""
    require(len(ids) > 0, 'empty predefined threshold window')
    full = bool(flags[1].all())
    original30 = bool(flags[3].all())
    result = dict(states=len(ids), **{name: int(v.sum()) for name, v in zip(PANELS, flags, strict=True)},
                  all_raw24=int(flags[0].all()), all_complete24=int(full),
                  all_strong24=int(flags[2].all()), all_original30=int(original30),
                  all_majority24=int(flags[4].all()), all_majority30=int(flags[5].all()))
    for panel in ('primary', 'public'):
        result.update({k: '' for k in (panel + '_intersection', panel + '_point_min',
                                       panel + '_intersection_over_half',
                                       *(d + '_' + panel for d in DATASETS))})
    margin_metrics = ('micro', 'fp', 'AUROC')
    result.update({d + '_least_' + k: '' for d in DATASETS[:2] for k in margin_metrics})
    if full:
        hits = view.intersection(ids)
        for panel, eligible, weak in (('primary', True, view.pop.weak), ('public', original30, view.weak)):
            if eligible:
                minimum = hits[panel + '_intersection']
                require(minimum <= weak[ids].min(), 'window intersection exceeds point support')
                result.update({k: n for k, n in hits.items() if k.endswith('_' + panel)
                               or k == panel + '_intersection'})
                result[panel + '_point_min'] = int(weak[ids].min())
                result[panel + '_intersection_over_half'] = int(minimum > HALF)
        for d in DATASETS[:2]:
            result.update({d + '_least_' + k: float(v) for k, v in
                           zip(margin_metrics, view.study.margin[d][ids].min(axis=0), strict=True)})
    return result


def state_label(axis, state):
    return dict(state=int(state), t_open=float(axis[state - 1]) if state else '-inf',
                t_closed=float(axis[state]) if state + 1 < len(axis) else '+inf')


def window_points(view, sample, label):
    axis = view.study.axes[sample.risk]
    for k, state in enumerate(sample.states):
        out = dict(**label, **state_label(axis, state))
        for j, arm in enumerate(ARMS):
            i = sample.ids[k, j]
            out.update({arm + '_' + name: int(flags[k, j])
                        for name, flags in zip(PANELS, sample.flags, strict=True)})
            out[arm + '_minimum24'] = int(view.pop.weak[i]) if i >= 0 else ''
            out[arm + '_minimum30'] = int(view.weak[i]) if sample.flags[3][k, j] else ''
        yield out


def consistency(rows, label):
    """Evaluate improvement in both preset windows, retaining missing and one-window gains."""
    for cut in (None, *CUTS):
        for arm in ARMS[1:]:
            for panel in ('primary', 'public'):
                out = dict(**label, cp31=cut_name(cut), arm=arm, panel=panel)
                delta = []
                strong = []
                for name, _, _, _ in WINDOWS:
                    before, after = (rows[(name, cut, side)] for side in (ARMS[0], arm))
                    a, b = (x[panel + '_intersection'] for x in (before, after))
                    value = '' if '' in (a, b) else b - a
                    delta.append(value)
                    strong.append(after['all_strong24'])
                    out[name + '_reference'] = a
                    out[name + '_candidate'] = b
                    out[name + '_delta'] = value
                    out[name + '_candidate_all_strong24'] = strong[-1]
                out['both_improved'] = '' if '' in delta else int(all(v > 0 for v in delta))
                out['candidate_all_strong24_in_both'] = int(all(strong))
                yield out


def summarize_windows(view, windows, tables, pair):
    """Export each preset by cut, by risk where applicable, and pooled."""
    full = {}
    for name, risks, lo, hi in WINDOWS:
        scopes = (risks,) + tuple((risk,) for risk in risks) if len(risks) > 1 else (risks,)
        for scope in scopes:
            for cut in (None, *CUTS):
                chosen = [sample for (window, risk, level), sample in windows.items()
                          if window == name and risk in scope and (cut is None or level == cut)]
                require(len(chosen) == len(scope) * (len(CUTS) if cut is None else 1),
                        'predefined risk and CP31 coverage')
                label = dict(**pair, window=name, risks='+'.join(scope), cp31=cut_name(cut), lo=lo, hi=hi)
                ids = np.concatenate([sample.ids for sample in chosen])
                patterns = np.sum([sample.support() for sample in chosen], axis=0, dtype=np.int64)
                tables['window_support'].append(dict(**label, states=len(ids), **support_columns(patterns)))
                tables['effects'].extend(effects(view, np.concatenate([sample.common() for sample in chosen]),
                                                 dict(**pair, scope='window', risk=label['risks'],
                                                      cp31=cut_name(cut), window=name)))
                window_flags = tuple(np.concatenate(parts) for parts in zip(*(sample.flags for sample in chosen),
                                                                            strict=True))
                for j, arm in enumerate(ARMS):
                    values = arm_window(view, ids[:, j], tuple(flags[:, j] for flags in window_flags))
                    tables['windows'].append(dict(**label, arm=arm, **values))
                    if scope == risks:
                        full[name, cut, arm] = values
    tables['consistency'].extend(consistency(full, pair))


def scan_quartet(view, replacement, upper, lines, tables):
    study = view.study
    u = view.u
    pair = dict(replacement=replacement, upper=upper)
    line_cols = {arm + '_line': line for arm, line in zip(ARMS, lines, strict=True)}
    states = np.arange(study.s, dtype=np.int64)
    windows = {}
    masks = {cut: u.LEVELS.index(cut) for cut in CUTS}
    support = np.empty((len(u.RISK), study.w, len(PANELS), 16), dtype=np.int64)
    common = []
    for r, risk in enumerate(u.RISK):
        by_cut = []
        for m, cut in enumerate(u.LEVELS):
            sample = cell(view, r, m, states, lines)
            patterns = support[r, m] = sample.support()
            check_native_counts(study, sample, lines, patterns)
            tables['support_cells'].append(dict(**pair, risk=risk, mask=m, cp31=cut,
                                                states=len(states), **line_cols, **support_columns(patterns)))
            by_cut.append(sample.common())
            if m in masks.values():
                for name, risks, lo, hi in WINDOWS:
                    if risk in risks:
                        part = state_bounds(study.axes[r], lo, hi)
                        sub = Cell(r, m, states[part], sample.ids[part].copy(),
                                   tuple(flags[part].copy() for flags in sample.flags))
                        windows[name, risk, cut] = sub
                        tables['window_points'].extend(window_points(
                            view, sub, dict(**pair, window=name, risk=risk, mask=m, cp31=cut)))
        common.append(by_cut)

    def summarize(scope, risk, cut, patterns, matching):
        matched = np.concatenate(matching)
        require(len(matched) == patterns[PANELS.index('complete24'), -1], 'all-arm support denominator')
        rows = dict(**pair, scope=scope, risk=risk, cp31=cut_name(cut))
        tables['support'].append(dict(**rows, states=int(patterns[0].sum()), **support_columns(patterns)))
        tables['effects'].extend(effects(view, matched, dict(**rows, window='')))
        if scope == 'all':
            tables['bottlenecks'].extend(bottlenecks(view, matched, rows))

    summarize('all', 'all', None, support.sum(axis=(0, 1)), [q for by_cut in common for q in by_cut])
    for r, risk in enumerate(u.RISK):
        summarize('risk', risk, None, support[r].sum(axis=0), common[r])
    for m, cut in enumerate(u.LEVELS):
        summarize('CP31', 'all', cut, support[:, m].sum(axis=0), [row[m] for row in common])
    summarize_windows(view, windows, tables, pair)


def source_receipts(view):
    """Tie this readout to the accepted scan, native points, paired draws and public controls."""
    root = view.u.ROOT
    common = root / 'common_summary.json'
    accepted = load(common)
    require(accepted['stamp'] == digest(accepted['report']) and accepted['report']['stage'] == STAGE
            and accepted['report']['sources'] == view.src, 'signed public comparison inputs')
    return dict(**view.src, public_comparison=hashfile(common),
                code={name: hashfile(HERE / name)
                      for name in ('lc_channels.py', 'test_lc_channels.py', 'CHANNELS.md', 'PLAN.md')},
                control={name: hashfile(HERE.parent / 'operations' / name)
                         for name in ('control.py', 'context.py', '../authority.py', '../current.json')})


def run(view, pp, verify):
    study = view.study
    require(tuple(view.u.DS) == DATASETS and len(view.u.RISK) == 13 and study.w == 15 and
            study.s == 16400 and view.u.TOTAL == 562848000, 'P49 accepted lattice size')
    sources = source_receipts(view)
    tables = {name: [] for name in ('support', 'support_cells', 'effects', 'bottlenecks',
                                    'window_support', 'windows', 'window_points', 'consistency')}
    arms = []
    for replacement, upper, lines in quartets(view.u):
        scan_quartet(view, replacement, upper, lines, tables)
        arms.append(dict(replacement=replacement, upper=upper, lines=dict(zip(ARMS, lines, strict=True))))
    expected = len(arms) * len(view.u.RISK) * study.w
    require(len(arms) == 8 and len(tables['support_cells']) == expected and len(tables['support']) ==
            len(arms) * (1 + len(view.u.RISK) + study.w), 'all eight four-arm groups and native cells')
    manifests = {}
    for name, rows in tables.items():
        pp.public(HERE / 'results' / 'channels', name, rows, verify, manifests, part=3200)
    require(sources == source_receipts(view), 'stable P49 channel inputs')
    report = dict(stage=STAGE, sources=sources, tables=manifests, arms=arms,
                  totals=[row for row in tables['support'] if row['scope'] == 'all'],
                  states_per_quartet=study.w * len(view.u.RISK) * study.s, draws=2000,
                  risk=list(view.u.RISK), cp31=list(view.u.LEVELS))
    study.ix.draw.fixed(view.u.ROOT / 'channels.json', dict(report=report, stamp=digest(report)), verify)
    print('accepted', STAGE, 'channels', verify, digest(report), expected, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    from action_slices import View, pp

    run(View(STAGE), pp, args.verify)


if __name__ == '__main__':
    main()

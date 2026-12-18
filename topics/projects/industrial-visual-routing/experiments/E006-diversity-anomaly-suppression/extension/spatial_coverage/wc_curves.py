"""Render P19 signed exports as deterministic SVGs and companion CSVs.

Source E006 runtime.sh and prepend "$R/expert/isolated" to PYTHONPATH for
the shared Matplotlib. Run with -m extension.spatial_coverage.wc_curves.
"""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import io
from itertools import product
from math import isclose, isfinite
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from extension.gpu_reports.export_assess import DATASETS, INDEX, LIMIT, _split, read
from extension.spatial_coverage.wc_effects import comparisons, contrasts
from extension.spatial_coverage.wc_routes import A, ARMS, CELLS, D, DESIGN, SUPPRESSION, WEIGHT


HERE = Path(__file__).resolve().parent
EXPORTED = HERE / 'results/evaluation'
OUT = HERE / 'results/curves'

BASE = 'AP192'
PLAIN = 'FL_plain'
METRICS = ('micro_tp', 'fp', 'tp', 'auroc', 'ap', 'micro_at_05')
QUALITY_AXES = {
    'micro_tp': ('Micro detections (images)', 1),
    'fp': ('False alarms (images)', 1),
    'auroc': ('Macro AUROC (pp)', 100),
    'ap': ('Macro AP (pp)', 100),
}
COUNT_COHORTS = {'micro_tp': 'micro', 'fp': 'normal', 'tp': 'positive'}
MECHANISM_TABLES = ('wc_diagnostics', 'wc_selection', 'wc_response')
MECHANISM_REFS = (BASE, 'WC01', 'WC05', PLAIN)
TABLES = ('quality', 'paired', 'interactions', 'transfers', *MECHANISM_TABLES, 'wc_mechanism_sources')
FAMILIES = comparisons()
TERMS = dict(contrasts())
GRID_GROUP = 'coverage_grid'
DOSES = {
    'variance': tuple(r for r in DESIGN if r['group'] == 'spatial'),
    'demand': tuple(r for r in DESIGN if r['group'] in ('spatial', 'demand') and r['v'] in (3., 'inf')),
    'lambda': tuple(r for r in DESIGN if r['group'] == 'lambda' or
                    (r['group'] == 'grid' and r['weighting'] == 'uniform' and not r['beta'])),
    'no_space': tuple(r for r in DESIGN if r['group'] == 'no_space'),
}

INK, MUTE, GRID = '#152c40', '#466177', '#dce5ea'
BLUE, TEAL, ORANGE, PURPLE, SLATE = '#4054a2', '#007c78', '#ca5929', '#825b98', '#667a8d'
DESIGN_STYLES = {
    'spatial': ('Spatial width', BLUE, '-', 'o'),
    'demand': ('Demand weighting', TEAL, '-', 's'),
    'grid': ('D × A × λ × suppression', ORANGE, '-', '^'),
    'lambda': ('Extended λ', PURPLE, '-', 'D'),
    'no_space': ('No space, λ = 4', SLATE, '-', 'v'),
}
DATASET_LABELS = dict(VisA='VisA', MVTec='MVTec AD', KSDD2='KSDD2')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keyed(rows, *fields):
    index = {tuple(row[field] for field in fields): row for row in rows}
    require(len(index) == len(rows), f'duplicate P19 rows for {fields}')
    return index


def number(row, field):
    value = float(row[field])
    require(isfinite(value), f'nonfinite {field}: {row}')
    return value


def close(a, b):
    return isclose(a, b, rel_tol=0, abs_tol=1e-10)


def quality_rows(rows):
    quality = {arm: row for (arm,), row in keyed(rows, 'arm').items()}
    required = {*ARMS, *[b for edges in FAMILIES.values() for _, b in edges]}
    require(len(quality) == 347 and required <= quality.keys(), 'incomplete P19 quality inventory')
    cohort = {c: int(quality[BASE][c]) for c in COUNT_COHORTS.values()}
    require(0 <= cohort['micro'] <= cohort['positive'] and min(cohort['normal'], cohort['positive']) > 0,
            'invalid P19 quality cohort')
    for arm, row in quality.items():
        require(row['category'] == 'ALL' and all(int(row[c]) == n for c, n in cohort.items()),
                f'quality cohort disagrees for {arm}')
        for metric in METRICS:
            value = number(row, metric)
            if metric in COUNT_COHORTS:
                require(value.is_integer() and 0 <= value <= cohort[COUNT_COHORTS[metric]],
                        f'invalid {metric} count for {arm}')
            else:
                require(0 <= value <= 1, f'invalid {metric} fraction for {arm}')
    return quality


def check_interval(row, point, size, bands):
    delta, lo, hi, radius, joint_lo, joint_hi = (
        number(row, key) for key in ('delta', 'low', 'high', 'radius', 'joint_low', 'joint_high'))
    valid = int(row['valid'])
    joint_valid = int(row.get('joint_valid', valid))
    band = radius, joint_valid
    group = row['group'], row['metric']
    require(close(delta, point) and lo <= hi and radius >= 0
            and close(joint_lo, delta - radius) and close(joint_hi, delta + radius)
            and 0 < joint_valid <= valid <= 2000 and int(row['family']) == size
            and band == bands.setdefault(group, band), f'inconsistent P19 interval: {row}')


def transfer_counts(row, metric):
    counts = tuple(int(row[f'{metric}_{side}']) for side in ('plus', 'minus', 'both', 'neither'))
    require(min(counts) >= 0, f'invalid P19 alarm transitions: {row}')
    return counts


def effect_rows(data, quality):
    paired = keyed(data['paired'], 'group', 'arm', 'reference', 'metric')
    transfers = keyed(data['transfers'], 'group', 'arm', 'reference')
    interactions = keyed(data['interactions'], 'group', 'contrast', 'metric')
    expected = {(group, a, b) for group, edges in FAMILIES.items() for a, b in edges}
    require(transfers.keys() == expected
            and paired.keys() == {(*edge, m) for edge in expected for m in METRICS}
            and interactions.keys() == set(product((GRID_GROUP,), TERMS, METRICS)),
            'incomplete P19 paired, transfer, or factorial inventory')
    bands = {}
    for (group, a, b, metric), row in paired.items():
        point = number(quality[a], metric) - number(quality[b], metric)
        check_interval(row, point, len(FAMILIES[group]), bands)
    texture_n = sum(transfer_counts(next(iter(transfers.values())), 'high_texture_fp'))
    for (_, a, b), row in transfers.items():
        for metric in (*COUNT_COHORTS, 'high_texture_fp'):
            counts = transfer_counts(row, metric)
            plus, minus, both, _ = counts
            n = texture_n if metric == 'high_texture_fp' else int(quality[a][COUNT_COHORTS[metric]])
            require(sum(counts) == n and plus + both == number(quality[a], metric)
                    and minus + both == number(quality[b], metric),
                    f'inconsistent P19 alarm transitions: {a} vs {b}, {metric}')
    for (_, term, metric), row in interactions.items():
        point = sum(weight * number(quality[arm], metric) for arm, weight in TERMS[term])
        check_interval(row, point, len(TERMS), bands)
    return paired, interactions, transfers


def mechanism_rows(data, quality, transfers):
    common = ('phase', 'stratum', 'arm')
    diagnostics = keyed(data['wc_diagnostics'], *common)
    selection = keyed(data['wc_selection'], *common, 'reference')
    response = keyed(data['wc_response'], *common, 'reference', 'selection_scope')
    baseline = quality[BASE]
    n_micro, n_normal, n_positive = (int(baseline[k]) for k in ('micro', 'normal', 'positive'))
    cohorts = {('test', 'all'): n_normal + n_positive, ('test', 'normal'): n_normal,
               ('test', 'defect'): n_positive, ('test', 'micro'): n_micro,
               ('test', 'other'): n_positive - n_micro}
    cohorts['normal', 'all'] = int(diagnostics['normal', 'all', ARMS[0]]['images'])
    expected = {(*cohort, a) for cohort, n in cohorts.items() if n for a in ARMS}
    require(cohorts['normal', 'all'] > 0 and diagnostics.keys() == expected
            and selection.keys() == {(*key, b) for key in expected for b in MECHANISM_REFS},
            'incomplete P19 mechanism cohort inventory')
    wanted_response = set()
    for key, row in diagnostics.items():
        phase, stratum, arm = key
        n = cohorts[phase, stratum]
        require(int(row['images']) == n, f'inconsistent P19 diagnostics denominator: {key}')
        for ref in MECHANISM_REFS:
            sel = selection[(*key, ref)]
            same = int(sel['same_set_images'])
            micro = n_micro if phase == 'test' and stratum in ('all', 'defect', 'micro') else 0
            require(int(sel['images']) == n and int(sel['micro_images']) == micro and 0 <= same <= n,
                    f'inconsistent P19 selection denominator: {key}, {ref}')
            for scope, count in (('all', n), ('same', same), ('different', n - same)):
                if count:
                    response_key = *key, ref, scope
                    wanted_response.add(response_key)
                    require(int(response[response_key]['images']) == count,
                            f'inconsistent P19 response denominator: {response_key}')
        if phase == 'test' and stratum in ('micro', 'normal', 'defect'):
            metric = {'micro': 'micro_tp', 'normal': 'fp', 'defect': 'tp'}[stratum]
            pair = transfers[BASE, arm, BASE]
            plus, minus, _, _ = transfer_counts(pair, metric)
            row = response[(*key, BASE, 'all')]
            require(int(row['alarm_on_images']) == plus and int(row['alarm_off_images']) == minus,
                    f'inconsistent mechanism and formal test alarms: {key}')
    require(response.keys() == wanted_response, 'unexpected P19 response cohort or scope')
    return diagnostics, selection, response


@dataclass
class PlotData:
    quality: dict
    paired: dict
    interactions: dict
    diagnostics: dict
    selection: dict
    response: dict


def collect(ds, loader=read):
    data = {name: loader('P19', ds, name) for name in TABLES}
    require(all(rows and all(row['dataset'] == ds for row in rows) for rows in data.values()),
            f'invalid P19 source dataset: {ds}')
    for name in MECHANISM_TABLES:
        data[name] = [row for row in data[name] if row['category'] == 'ALL']
    quality = quality_rows(data['quality'])
    pairs, terms, transfers = effect_rows(data, quality)
    mechanisms = mechanism_rows(data, quality, transfers)
    data['interactions'] = [
        dict(row, terms=' '.join(f'{weight:+.17g}*{arm}' for arm, weight in TERMS[row['contrast']]))
        for row in data['interactions']
    ]
    return PlotData(quality, pairs, terms, *mechanisms), data


def source_rows(ds, raw):
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8'), newline='')))
    rows = [row for row in rows if row['table'] in TABLES]
    require({row['table'] for row in rows} == set(TABLES), f'incomplete P19 export index: {ds}')
    require(len({(row['run_id'], row['receipt_sha256']) for row in rows}) == 1,
            f'P19 export links multiple assessment receipts: {ds}')
    for row in rows:
        yield dict(dataset=ds, export_index=f'results/evaluation/{ds}/{INDEX}', **row)


def csv_files(name, rows):
    stream = io.StringIO(newline='')
    fields = tuple(dict.fromkeys(field for row in rows for field in row))
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    parts = list(_split(stream.getvalue().encode('utf-8')))
    for part, (raw, _) in enumerate(parts, 1):
        suffix = '' if len(parts) == 1 else f'.part{part:04}'
        yield f'{name}{suffix}.csv', raw


def publish(folder, outputs, verify=False):
    require(all(0 < len(raw) < LIMIT for raw in outputs.values()), 'invalid P19 curve artifact size')
    if verify or folder.exists():
        require(folder.is_dir() and {p.name for p in folder.iterdir()} == outputs.keys(),
                f'curve output inventory differs: {folder}')
        changed = [name for name, raw in outputs.items() if (folder / name).read_bytes() != raw]
        require(not changed, f'curve bytes differ in {folder}: {", ".join(changed)}')
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.wc-curves-', dir=folder.parent) as directory:
        sealed = Path(directory) / folder.name
        sealed.mkdir()
        for name, raw in outputs.items():
            (sealed / name).write_bytes(raw)
        sealed.rename(folder)


def canvas(plt, datasets, headings, title, subtitle, footer):
    width, height = 14.2, 2.45 + 2.42 * len(datasets)
    fig, axes = plt.subplots(len(datasets), len(headings), figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=.101, right=.979, bottom=.84 / height, top=1 - 1.65 / height,
                        wspace=.36, hspace=.60)
    fig.text(.045, 1 - .22 / height, title, fontsize=18, weight='bold', va='top')
    fig.text(.045, 1 - .55 / height, subtitle, fontsize=10, color=MUTE, va='top')
    fig.text(.045, .18 / height, footer, fontsize=9, color=MUTE)
    for ax, heading in zip(axes[0], headings, strict=True):
        ax.set_title(heading, fontsize=11, pad=9)
    return fig, axes


def legend(fig, entries):
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=color, ls=line, marker=marker, ms=5, label=label)
               for label, color, line, marker in entries]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.045, 1 - .83 / fig.get_figheight()),
               frameon=False, ncol=len(entries), borderaxespad=0, fontsize=9)


def y_axis(ax, extent, integral=False, label=''):
    from matplotlib.ticker import MaxNLocator

    extent = max(extent * 1.15, 1 if integral else .02)
    ax.set_ylim(-extent, extent)
    ax.set_ylabel(label, fontsize=10, labelpad=8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=integral))
    ax.axhline(0, color=MUTE, linewidth=.8, alpha=.55, zorder=1)
    ax.grid(axis='y')


def dose_figure(plt, tables, ticks, curves, extras, title, subtitle, footer):
    fig, axes = canvas(plt, tables, [label for label, _ in QUALITY_AXES.values()],
                       title, subtitle, footer)
    legend(fig, [style for style, _ in curves] +
           [(label, color, 'None', marker) for label, color, marker, *_ in extras])
    for (ds, data), row in zip(tables.items(), axes, strict=True):
        for j, (ax, (metric, (_, scale))) in enumerate(zip(row, QUALITY_AXES.items(), strict=True)):
            extent = 0
            for i, ((_, color, ls, marker), arms) in enumerate(curves):
                values = [data.paired[BASE, a, BASE, metric] for a in arms]
                points, low, high = ([scale * number(p, k) for p in values]
                                     for k in ('delta', 'low', 'high'))
                shift = 0 if len(curves) == 1 else (-.045, .045)[i]
                x = [p + shift for p in range(len(points))]
                ax.vlines(x, low, high, color=color, alpha=.48, linewidth=.85)
                ax.plot(x, points, color=color, ls=ls, marker=marker, ms=3.6, linewidth=1.35)
                extent = max(extent, *(abs(v) for xs in (points, low, high) for v in xs))
            for _, color, marker, positions, arms in extras:
                values = [scale * (number(data.quality[a], metric) - number(data.quality[BASE], metric))
                          for a in arms]
                ax.scatter(positions, values, c=color, marker=marker, s=26, zorder=5)
                extent = max(extent, *map(abs, values))
            ax.set_xlim(-.35, len(ticks) - .6)
            ax.set_xticks(range(len(ticks)), ticks)
            y_axis(ax, extent, integral=scale == 1, label=DATASET_LABELS[ds] if j == 0 else '')
    return fig


def spatial_figure(plt, tables):
    arms = DOSES['variance']
    return dose_figure(
        plt, tables, [f"{r['v']:g}" if r['v'] != 'inf' else '∞' for r in arms],
        [(('Uniform demand', BLUE, '-', 'o'), [r['arm'] for r in arms])],
        [('P5 FL_plain', ORANGE, 'D', [len(arms) - .82], [PLAIN])],
        'Coverage width under uniform demand',
        'P19 • Changes from AP192. All coverage arms have λ = 0.',
        'Tested variances (grid cells²) appear at equal spacing. ∞ removes the spatial factor. '
        'Whiskers show paired pointwise 95% intervals. pp = percentage points.')


def demand_figure(plt, tables):
    curves = []
    for v, style in ((3., ('Variance 3', BLUE, '-', 'o')), ('inf', ('No spatial taper', TEAL, '--', 's'))):
        arms = sorted((r for r in DOSES['demand'] if r['v'] == v), key=lambda r: r['k'])
        curves.append((style, [r['arm'] for r in arms]))
    return dose_figure(
        plt, tables, ('Uniform', 'Top 6', 'Top 96', 'Top 384'), curves, (),
        'Demand weighting with and without spatial taper',
        'P19 • Changes from AP192. All arms have λ = 0.',
        'Weighted arms allocate half their demand to the displayed three-layer hotspot set. '
        'Whiskers show paired pointwise 95% intervals. pp = percentage points.')


def anomaly_figure(plt, tables):
    curves = []
    styles = (('AP signal', BLUE, '-', 'o'), ('Three-layer rank', TEAL, '--', 's'))
    for signal, style in zip(A, styles, strict=True):
        arms = sorted((r for r in DOSES['lambda'] if r['anomaly'] == signal), key=lambda r: r['lam'])
        curves.append((style, ['WC01', *(r['arm'] for r in arms)]))
    untapered = {r['anomaly']: r['arm'] for r in DOSES['no_space']}
    return dose_figure(
        plt, tables, ('0', '1/16', '1', '4', '16', '256'), curves,
        [('No taper, AP', BLUE, 'D', [2.85], [untapered['ap']]),
         ('No taper, rank', TEAL, 'D', [3.15], [untapered['signal']])],
        'Anomaly weight without suppression',
        'P19 • Changes from AP192. Coverage demand is uniform. Lines use variance 3.',
        'Horizontal axis shows tested λ values at equal spacing. Diamonds mark λ = 4 without taper. '
        'Whiskers show paired pointwise 95% intervals. pp = percentage points.')


def primary_metric(ds):
    return 'ap' if ds == 'KSDD2' else 'micro_tp'


def suppression_figure(plt, tables):
    panels = tuple(product(D, A))
    labels = ('Uniform D · AP A', 'Uniform D · rank A', 'Top 96 D · AP A', 'Top 96 D · rank A')
    fig, axes = canvas(
        plt, tables, labels, 'Quality across suppression strengths and scopes',
        'P19 • Change from AP192 in micro detections (VisA, MVTec AD) or macro AP (KSDD2).',
        'Local constrains only C to a one-cell Chebyshev neighborhood. Off corresponds to β = 0. '
        'Each arm applies its own calibrated cutoff. pp = percentage points.')
    styles = (('λ = 1', BLUE, '-', 'o'), ('λ = 16', TEAL, '--', 's'))
    legend(fig, styles)
    ticks = ('Off', 'Global\nβ=.25', 'Local\nβ=.25', 'Global\nβ=4', 'Local\nβ=4')
    for (ds, data), row in zip(tables.items(), axes, strict=True):
        metric = primary_metric(ds)
        _, scale = QUALITY_AXES[metric]
        profiles = [[
            [scale * number(data.paired[BASE, CELLS[d, a, weight, b, local], BASE, metric], 'delta')
             for b, local in SUPPRESSION] for weight in WEIGHT
        ] for d, a in panels]
        extent = max(abs(v) for panel in profiles for line in panel for v in line)
        for j, (ax, panel) in enumerate(zip(row, profiles, strict=True)):
            for points, (_, color, ls, marker) in zip(panel, styles, strict=True):
                ax.plot(range(len(ticks)), points, color=color, ls=ls, marker=marker,
                        linewidth=1.45, ms=3.8)
            ax.set_xlim(-.24, len(ticks) - .76)
            ax.set_xticks(range(len(ticks)), ticks, fontsize=8.5)
            y_axis(ax, extent, integral=scale == 1,
                   label=DATASET_LABELS[ds] + ('\n(pp)' if scale == 100 else '\n(images)') if j == 0 else '')
    return fig


def factorial_figure(plt, tables):
    from matplotlib.ticker import MaxNLocator

    def term_label(term):
        return ' × '.join({'lambda': 'λ', 'beta': 'β', 'local': 'scope'}.get(f, f) for f in term.split('*'))

    order = sorted(TERMS, key=lambda term: term.count('*'))
    fig, grid = plt.subplots(1, len(tables), figsize=(14.2, 13), squeeze=False, sharey=True)
    fig.subplots_adjust(left=.166, right=.976, bottom=.074, top=.862, wspace=.34)
    fig.text(.045, .979, 'Prespecified factorial contrasts', fontsize=18, weight='bold', va='top')
    fig.text(.045, .952, 'P19 • Positive-weight mean minus negative-weight mean in the 40-arm grid.',
             fontsize=10, color=MUTE, va='top')
    legend(fig, [('Pointwise 95% interval', BLUE, '-', 'o'),
                 ('Simultaneous 95% band', '#a6b5cb', '-', ''),
                 ('Simultaneous interval excludes zero', TEAL, 'None', 'o')])
    fig.text(.045, .034, 'D = top 96 − uniform. A = three-layer rank − AP. '
             'λ = 16 − 1. On = enabled mean − off. β = 4 − .25. scope = local − global.',
             fontsize=9, color=MUTE)
    fig.text(.045, .017, 'β and scope contrasts use enabled states. Bands cover all 39 terms within each dataset '
             'and metric. Each column has its own horizontal scale.', fontsize=9, color=MUTE)
    for (ds, data), ax in zip(tables.items(), grid[0], strict=True):
        metric = primary_metric(ds)
        metric_label, scale = QUALITY_AXES[metric]
        ax.set_title(DATASET_LABELS[ds] + ' · ' + metric_label, fontsize=11, pad=8)
        for i, name in enumerate(order):
            record = data.interactions[GRID_GROUP, name, metric]
            delta, lo, hi, joint_lo, joint_hi = (scale * number(record, k) for k in
                                                   ('delta', 'low', 'high', 'joint_low', 'joint_high'))
            color = TEAL if joint_lo > 0 or joint_hi < 0 else BLUE
            ax.hlines(i, joint_lo, joint_hi, color='#a6b5cb', linewidth=3, zorder=2)
            ax.hlines(i, lo, hi, color=color, linewidth=1.1, zorder=3)
            ax.plot(delta, i, 'o', color=color, ms=3.4, zorder=4)
        ax.set_ylim(len(order) - .5, -.5)
        ax.axvline(0, color=MUTE, linewidth=.9, alpha=.7)
        ax.margins(x=.075)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis='x')
    grid[0, 0].set_yticks(range(len(order)), [term_label(term) for term in order], fontsize=8.5)
    return fig


MECHANISM_PANELS = (
    ('micro_top6_delta_cells', 'micro_mask_delta_pp'),
    ('normal_outside_top96_delta_cells', 'normal_cutoff_adjusted_delta'),
    ('micro_mask_delta_pp', 'micro_net_alarms'),
    ('micro_gain_sum', 'micro_anomaly_contribution'),
)


def mechanism_points(ds, data):
    for arm in DESIGN:
        a = arm['arm']
        micro = data.selection.get(('test', 'micro', a, BASE))
        normal = data.selection['test', 'normal', a, BASE]
        normal_response = data.response['test', 'normal', a, BASE, 'all']
        point = dict(dataset=ds, arm=a, reference=BASE, group=arm['group'], normal_images=int(normal['images']),
                     micro_images=0, normal_outside_top96_delta_cells=-number(normal, 'top96_delta_mean'),
                     normal_cutoff_adjusted_delta=number(normal_response, 'cutoff_adjusted_delta_mean'),
                     **dict.fromkeys(('micro_top6_delta_cells', 'micro_mask_delta_pp', 'micro_net_alarms',
                                      'micro_gain_sum', 'micro_anomaly_contribution'), ''))
        if micro is not None:
            response = data.response['test', 'micro', a, BASE, 'all']
            diag = data.diagnostics['test', 'micro', a]
            point.update(micro_images=int(micro['images']), micro_top6_delta_cells=number(micro, 'top6_192_delta_mean'),
                         micro_mask_delta_pp=100 * number(micro, 'micro_coverage_delta_mean'),
                         micro_net_alarms=int(response['alarm_on_images']) - int(response['alarm_off_images']),
                         micro_gain_sum=number(diag, 'gain_sum_mean'),
                         micro_anomaly_contribution=number(diag, 'anomaly_contribution_mean'))
        yield point


def mechanism_figure(plt, tables):
    from matplotlib.ticker import MaxNLocator

    headings = ('Hotspot retention', 'Normal-image response', 'Micro detections', 'Objective components')
    labels = ('Δ Top-6 hits (cells)', 'Δ Cells outside top 96', 'Δ Micro mask coverage (pp)', 'Cumulative D')
    ylabels = ('Δ Mask coverage (pp)', 'Δ Score minus cutoff', 'New alarms − lost alarms', 'Σ λ[A − βC]₊')
    fig, axes = canvas(
        plt, tables, headings, 'Coverage geometry and model response',
        'P19 • Each point is a P19 arm. Δ compares against AP192 on the same images.',
        'First, third and fourth panels use micro images. Outside top 96 refers to the three-layer ranking. '
        'Objective components use each arm’s own kernel and weights.')
    legend(fig, [(label, color, 'None', marker) for label, color, _, marker in DESIGN_STYLES.values()])
    for (ds, data), row in zip(tables.items(), axes, strict=True):
        points = defaultdict(list)
        for point in mechanism_points(ds, data):
            points[point['group']].append(point)
        micro = data.diagnostics.get(('test', 'micro', ARMS[0]))
        n = int(micro['images']) if micro else 0
        for j, (ax, (x_field, y_field)) in enumerate(zip(row, MECHANISM_PANELS, strict=True)):
            for group, (_, color, _, marker) in DESIGN_STYLES.items():
                values = [(p[x_field], p[y_field]) for p in points[group] if p[x_field] != '']
                if values:
                    x, y = zip(*values)
                    ax.scatter(x, y, color=color, alpha=.64, s=17, marker=marker, linewidths=.45,
                               edgecolors='white', zorder=3)
            if n or j == 1:
                ax.axhline(0, color=MUTE, linewidth=.8, alpha=.55)
                if j < 3:
                    ax.axvline(0, color=MUTE, linewidth=.8, alpha=.55)
            else:
                ax.text(.5, .5, 'No micro images', ha='center', transform=ax.transAxes)
            ax.set_xlabel(labels[j], fontsize=9, labelpad=4)
            y_label = f'{DATASET_LABELS[ds]} · n={n}\n{ylabels[j]}' if j == 0 else ylabels[j]
            ax.set_ylabel(y_label, fontsize=9, labelpad=4)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=j == 2))
            ax.grid()
    return fig


FIGURES = {
    'coverage_width': spatial_figure,
    'demand_weight': demand_figure,
    'anomaly_weight': anomaly_figure,
    'suppression': suppression_figure,
    'factorial': factorial_figure,
    'mechanism': mechanism_figure,
}


def render(tables):
    import matplotlib as mpl

    mpl.use('Agg')
    from matplotlib import pyplot as plt

    style = {'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelcolor': MUTE,
             'text.color': INK, 'xtick.color': MUTE, 'ytick.color': MUTE,
             'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
             'axes.spines.bottom': False, 'axes.axisbelow': True, 'xtick.major.size': 0,
             'ytick.major.size': 0, 'grid.color': GRID, 'grid.linewidth': .65,
             'figure.facecolor': 'white', 'axes.facecolor': 'white',
             'svg.fonttype': 'path', 'svg.hashsalt': 'ivr-e006-p19-coverage'}
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(style)
        for name, draw in FIGURES.items():
            fig = draw(plt, tables)
            try:
                stream = io.BytesIO()
                title = fig.texts[0].get_text()
                fig.savefig(stream, format='svg', metadata={'Date': None, 'Title': f'E006 P19 · {title}',
                                                           'Creator': 'VTC Research / E006'})
                yield name + '.svg', stream.getvalue()
            finally:
                plt.close(fig)


def run(datasets, destination, verify=False):
    tables = {}
    records = defaultdict(list)
    for ds in datasets:
        path = EXPORTED / ds / INDEX
        index = path.read_bytes()
        tables[ds], data = collect(ds)
        require(path.read_bytes() == index, f'P19 export index changed: {path}')
        records['sources'].extend(source_rows(ds, index))
        records['mechanism_points'].extend(mechanism_points(ds, tables[ds]))
        for name, rows in data.items():
            records[name].extend(rows)
    records['design'].extend(DESIGN)
    outputs = dict(item for name, rows in records.items() for item in csv_files(name, rows))
    outputs.update(render(tables))
    publish(destination, outputs, verify)
    print(f'{"Verified" if verify else "Rendered"} {", ".join(datasets)}: {len(outputs)} files in {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', nargs='+', choices=DATASETS, metavar='DATASET',
                        help='read selected exports and write to E006 scratch')
    parser.add_argument('--verify', action='store_true', help='compare all files against a fresh rendering')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'source E006 runtime.sh with GPU disabled')
    if args.preview:
        if len(set(args.preview)) != len(args.preview):
            parser.error('preview dataset names must be unique')
        datasets = tuple(ds for ds in DATASETS if ds in args.preview)
        destination = Path(os.environ['R']) / 'tmp/wc_curves' / '_'.join(datasets)
    else:
        datasets, destination = DATASETS, OUT
    run(datasets, destination, args.verify)


if __name__ == '__main__':
    main()

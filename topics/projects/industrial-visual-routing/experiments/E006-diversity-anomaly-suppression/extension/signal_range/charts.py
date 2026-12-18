"""Publish accepted P37 CSVs and render the signal-family and four-layer gain figures."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from io import BytesIO, StringIO
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter
import numpy as np

from common6 import R, digest, load, require, sha
import plots6 as style
from plots6 import plt

ROOT = R / 'extension/signal_range/summary'
OUT = Path(__file__).resolve().parent / 'results'
PREVIEW = R / 'tmp/p37-charts-preview'
TABLES = ('P34', 'axes', 'cp', 'criteria', 'floors', 'groups', 'intervals', 'leaders')
FAMILIES = ('tail', 'shape', 'window', 'cluster', 'adaptive', 'gate', 'post', 'mean4')
LAYERS = ('three', 'four', 'late')
FULL = 'spare_iso_omit'
COUNTS = (FULL, 'distinct', 'strict', 'distinct_strict')
SOURCE_DIGEST = 'bd1dba22b6948fdafdaa991ba19e181bf117e27310dc02caf0cb23870778ca94'
CAUTION = '名义参数位可产生相同分数。去重使用三库校准和测试的逐产品原分。位置数和同分组数均不作为独立机会数。'
BOOTSTRAP = '每库 2,000 次配对重抽并重新校准。每次检查同时胜过 24 项，随后取三库胜出比例的最小值。'


def source():
    receipt = load(ROOT / 'accepted.json')
    content = {key: value for key, value in receipt.items() if key not in ('digest', 'sealed')}
    require(receipt['digest'] == digest(content) == SOURCE_DIGEST and receipt['mode'] == 'paired' and
            receipt['phase'] == 'P37' and set(receipt['tables']) == set(TABLES) and
            receipt['settings']['draws'] == 2000, 'P37 sealed complete summary')
    sources = {}
    rows = {}
    for key in TABLES:
        raw = (ROOT / (key + '.csv')).read_bytes()
        parsed = list(csv.DictReader(StringIO(raw.decode('utf-8'))))
        mark = receipt['tables'][key]
        require(sha(raw) == mark['sha256'] and len(raw) == mark['bytes'] and len(parsed) == mark['rows'],
                'P37 CSV evidence ' + key)
        sources[key] = raw
        rows[key] = parsed
    require([row['risk'] for row in rows['axes']] == receipt['settings']['risks'], 'P37 risk order')
    return receipt, sources, rows


def counts(row):
    a, b, c, d = (int(row[key] or 0) for key in COUNTS)
    require(0 <= d <= min(b, c) and max(b, c) <= a, 'P37 native and deduplicated counts')
    return a, b, c, d


def majority_ranges(axes, intervals):
    by_risk = {row['risk']: row for row in axes}
    ranges = defaultdict(list)
    for row in intervals:
        if row['sample'] != 'majority':
            continue
        a = by_risk[row['risk']]
        lo, hi = int(row['lowest_min']), int(row['best_min'])
        positions = int(row['positions'])
        require(1000 < lo <= hi <= 2000 and positions == int(row['strict']), 'P37 majority range')
        keys = [(a['family'],)]
        if a['family'] == 'tail':
            keys.append((a['feature'], int(a['k'])))
        for key in keys:
            ranges[key].append((lo, hi, positions))
    return ranges


def panel_values(axes, groups, intervals, totals):
    families = {row['family']: row for row in groups if row['factors'] == 'family'}
    layers = {(row['layer'], int(row['k'])): row for row in groups if row['factors'] == 'k×layer'}
    ks = sorted({int(row['k']) for row in axes if row['family'] == 'tail'})
    require(tuple(sorted(families)) == tuple(sorted(FAMILIES)) and
            set(layers) == {(label, k) for label in LAYERS for k in ks}, 'P37 family and layer/k census')
    require(sum(int(row[FULL]) for row in families.values()) == totals[FULL] and
            sum(int(row[FULL]) for row in layers.values()) == int(families['tail'][FULL]) and
            sum(int(row['strict'] or 0) for row in families.values()) == totals['strict'],
            'P37 census sums')
    ranges = majority_ranges(axes, intervals)
    for key, row in [*((key, row) for key, row in layers.items()),
                     *(((key,), row) for key, row in families.items())]:
        span = ranges.get(key, ())
        require(sum(n for _, _, n in span) == int(row['strict'] or 0) and
                (not span or max(hi for _, hi, _ in span) == int(row['best_min'])), 'P37 range coverage')
    return families, layers, ks, ranges


def period(span):
    if not span:
        return ''
    lo = min(lo for lo, _, _ in span) / 20
    hi = max(hi for _, hi, _ in span) / 20
    return f'{lo:.2f}–{hi:.2f}'


def inset_matrix(ax, values, xticks, yticks, cmap, scale, labels, font=8.0):
    view = np.ma.masked_where(values == 0, values)
    palette = plt.get_cmap(cmap).copy()
    palette.set_bad(style.LIGHT)
    ax.imshow(view, aspect='auto', cmap=palette, norm=scale, interpolation='nearest')
    ax.set_xticks(range(len(xticks)), xticks, fontsize=9)
    ax.set_yticks(range(len(yticks)), yticks, fontsize=9.2)
    ax.tick_params(axis='both', pad=6)
    ax.set_xticks(np.arange(-.5, len(xticks), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(yticks), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.6)
    ax.tick_params(which='minor', length=0)
    for i, j in np.ndindex(values.shape):
        v = values[i, j]
        ax.text(j, i, labels[i][j], ha='center', va='center', fontsize=font,
                color='white' if v and scale(v) > .62 else style.INK)


def family_figure(rows, totals):
    families, layers, ks, ranges = panel_values(rows['axes'], rows['groups'], rows['intervals'], totals)
    fig = plt.figure(figsize=(16.0, 8.7))
    style.heading(fig, '各信号族、尾部层与 k 的完整通过数',
                  'E006 / P37　　2,467 个风险轴　　8 个动作方向　　29 个 CP31 阈值标记', width=.047)

    max_count = max(int(v[FULL]) for v in families.values())
    count_norm = LogNorm(1, max_count)
    half_norm = LogNorm(1, totals['strict'])
    rate_norm = Normalize(50, 54)
    chart = fig.add_axes([.102, .309, .317, .505])
    chart.set_xlim(-.5, 4.5)
    chart.set_ylim(len(FAMILIES) - .5, -.5)
    chart.set_title('按信号族', loc='left', pad=36, fontsize=12, weight='bold')
    chart.xaxis.tick_top()
    chart.set_xticks(range(5), ['完整通过', '按原分\n去重', '弱库过半', '过半后\n去重', '过半率\n范围 (%)'],
                     fontsize=8.8, multialignment='center')
    chart.set_yticks(range(len(FAMILIES)), [f'{v}  ·  {families[v]["axes"]} 轴' for v in FAMILIES], fontsize=8.8)
    chart.tick_params(axis='both', pad=7)
    colors = ('Blues', 'Blues', 'BuGn', 'BuGn', 'BuGn')
    scales = (count_norm, count_norm, half_norm, half_norm, rate_norm)
    for i, key in enumerate(FAMILIES):
        stats = counts(families[key])
        span = ranges.get((key,), ())
        values = (*stats, max((hi for _, hi, _ in span), default=0) / 20)
        labels = (*(f'{v:,}' for v in stats), period(span))
        for j, (v, label, cmap, scale) in enumerate(zip(values, labels, colors, scales, strict=True)):
            color = plt.get_cmap(cmap)(scale(v)) if v else style.LIGHT
            chart.axhspan(i - .46, i + .46, xmin=(j + .035) / 5, xmax=(j + .965) / 5,
                          color=color, lw=0)
            chart.text(j, i, label, ha='center', va='center', fontsize=8.8,
                       color='white' if v and scale(v) > .62 else style.INK)

    metrics = (
        ('完整通过的名义位置', 0, 'Blues', count_norm),
        ('按三库原分去重的完整通过位置', 1, 'Blues', count_norm),
        ('弱库严格过半的名义位置 / 同分组', 2, 'BuGn', half_norm),
        ('弱库严格过半的保持率范围 (%)', 4, 'BuGn', rate_norm),
    )
    for j, (title, field, color, scale) in enumerate(metrics):
        ax = fig.add_axes([.464, .754 - .174 * j, .510, .100])
        ax.set_title(title, loc='left', pad=8, fontsize=11, weight='bold')
        values = np.zeros((len(LAYERS), len(ks)))
        labels = []
        for i, layer in enumerate(LAYERS):
            row = []
            for q, k in enumerate(ks):
                code = (layer, k)
                stats = counts(layers[code])
                span = ranges.get(code, ())
                v = stats[field] if field < 4 else max((hi for _, hi, _ in span), default=0) / 20
                values[i, q] = v
                if field < 2:
                    row.append(f'{v:,}')
                elif field == 2:
                    row.append(f'{v:,}\n{stats[3]:,}' if v else '0')
                else:
                    row.append(period(span).replace('–', '–\n'))
            labels.append(row)
        inset_matrix(ax, values, [str(k) if j == 3 else '' for k in ks], LAYERS, color, scale, labels, font=7.0)
        if j == 3:
            ax.set_xlabel('尾部宽度 k（最强位置数）', labelpad=6)

    fig.text(.047, .183, '过半率范围是各组所有严格过半位置的最小值至最大值。该组没有过半位置时，范围留空。', fontsize=9.4, color=style.MUTE)
    fig.text(.047, .142, BOOTSTRAP, fontsize=9.4, color=style.MUTE)
    fig.text(.047, .101, CAUTION, fontsize=9.4, color=style.MUTE)
    fig.text(.047, .060, '数据源　summary/axes.csv、summary/groups.csv、summary/intervals.csv。', fontsize=9.0, color=style.MUTE)
    return fig


def gain_values(rows):
    sample = sorted((row for row in rows['axes'] if row['family'] == 'tail' and row['feature'] == 'four'
                     and row['k'] == '2'), key=lambda row: float(row['g']))
    grid = np.asarray([float(row['g']) for row in sample])
    registered = {float(row['g']) for row in rows['groups'] if row['factors'] == 'g'}
    require(len(grid) == len(registered) and set(grid) == registered and np.all(np.diff(grid) > 0) and
            grid[0] < 0 < grid[-1] and 0 in grid, 'P37 complete signed gain sweep')
    grouped = [row for row in rows['groups'] if row['factors'] == 'k×layer' and
               (row['layer'], row['k']) == ('four', '2')]
    require(len(grouped) == 1 and sum(int(row[FULL]) for row in sample) == int(grouped[0][FULL]) and
            sum(int(row['strict'] or 0) for row in sample) == int(grouped[0]['strict']),
            'P37 four/k=2 native and strict counts')
    v = np.asarray([counts(row) for row in sample])
    rates = np.array([float(row['best_min']) / 2000 if row['best_min'] else np.nan for row in sample])
    require(np.array_equal(np.isfinite(rates), v[:, 0] > 0) and
            np.array_equal(rates > .50, v[:, 2] > 0), 'P37 only complete points have rates')
    require(all(not row['best_min'] or min(int(row[d + '_wins']) for d in ('VisA', 'MVTec', 'KSDD2')) ==
                int(row['best_min']) for row in sample), 'P37 minimum across libraries')
    return grid, v, rates


def gain_label(g):
    if abs(g) == 2. ** -10:
        return '-1/1024' if g < 0 else '1/1024'
    return f'{g:g}'


def gain_figure(rows):
    g, counts_at_gain, rates = gain_values(rows)
    x = np.arange(len(g))
    zero = int(np.flatnonzero(g == 0)[0])
    full, distinct, strict, _ = counts_at_gain.T
    fig, (counts_ax, rate_ax) = plt.subplots(2, 1, sharex=True, figsize=(15.8, 7.6),
                                                 gridspec_kw={'height_ratios': [1.14, 1]})
    fig.subplots_adjust(left=.093, right=.977, top=.763, bottom=.233, hspace=.34)
    style.heading(fig, 'four · k=2 的整图均值项扫描',
                  f'E006 / P37　　Tₖ − gB　　{len(g)} 个 g 档位共用动作、CP31 标记和评分协议', width=.047)
    fig.legend(handles=[Line2D([], [], color=style.INDIGO, marker='o', lw=1.8, label='完整通过'),
                        Line2D([], [], color=style.TEAL, marker='s', mfc='white', ls='--', lw=1.3,
                               label='完整通过后按原分去重'),
                        Line2D([], [], marker='s', color=style.ORANGE, ls='', label='弱库严格过半')],
               loc='upper left', bbox_to_anchor=(.087, .858), ncol=3, frameon=False, fontsize=9.8)
    for ax in (counts_ax, rate_ax):
        ax.axvspan(zero - .43, zero + .43, color=style.SEA, lw=0)
        ax.grid(axis='y')
        ax.set_xlim(-.55, len(g) - .45)
        ax.tick_params(axis='both', labelsize=9, pad=6)
    counts_ax.plot(x, full, color=style.INDIGO, marker='o', ms=4.0, lw=1.8, zorder=3)
    counts_ax.plot(x, distinct, color=style.TEAL, marker='s', mfc='white', ms=3.4, lw=1.25,
                   ls='--', zorder=4)
    counts_ax.bar(x[strict > 0], strict[strict > 0], width=.50, color=style.ORANGE, zorder=2)
    counts_ax.set_ylim(-max(full) * .055, max(full) * 1.13)
    counts_ax.set_ylabel('参数位或同分组数', labelpad=12, fontsize=9.7)
    counts_ax.yaxis.set_major_locator(MultipleLocator(5000))
    counts_ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.0f}'))
    rate_ax.axhline(.50, color=style.MUTE, ls='--', lw=1.0)
    rate_ax.plot(x, rates, color=style.INDIGO, marker='o', ms=4.3, lw=1.7)
    winners = rates > .50
    rate_ax.scatter(x[winners], rates[winners], facecolor=style.ORANGE, edgecolor='white', lw=.55,
                    s=26, zorder=4)
    rate_ax.set_ylim(.31, .575)
    rate_ax.set_title('各档完整通过位置中的最高值', loc='left', pad=8, fontsize=10.4)
    rate_ax.set_ylabel('最弱库保持率', labelpad=12, fontsize=9.7)
    rate_ax.yaxis.set_major_locator(MultipleLocator(.05))
    rate_ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    rate_ax.set_xticks(x, [gain_label(v) for v in g], rotation=57, ha='right', rotation_mode='anchor', fontsize=8.3)
    rate_ax.set_xlabel('整图均值系数 g（档位按数值排序，等距排布）', labelpad=7, fontsize=9.4)
    fig.text(.047, .095, '零位以浅绿标出。无完整通过位置时，计数为 0，保持率留空。连线只连接相邻档位的实测值。', fontsize=9.1, color=style.MUTE)
    fig.text(.047, .062, BOOTSTRAP, fontsize=9.1, color=style.MUTE)
    fig.text(.047, .029, '数据源　summary/axes.csv、summary/groups.csv。' + CAUTION, fontsize=9.1, color=style.MUTE)
    return fig


def publish(path, raw, verify):
    if verify or path.exists():
        require(path.read_bytes() == raw, 'P37 publication drift ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(raw)
        temporary.flush()
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            require(path.read_bytes() == raw, 'P37 publication race ' + str(path))


def render(preview, verify):
    receipt, sources, rows = source()
    style.configure()
    out = PREVIEW if preview else OUT
    for key, raw in sources.items():
        publish(out / 'summary' / f'{key}.csv', raw, verify)
    for tag, name, fig in (
        ('signal-families', 'P37 各信号族、尾部层与 k 的完整通过数', family_figure(rows, receipt['summary'])),
        ('four-k2-gain', 'P37 four · k=2 的整图均值项扫描', gain_figure(rows)),
    ):
        stream = BytesIO()
        fig.savefig(stream, format='svg', metadata={'Date': None, 'Title': name, 'Creator': 'VTC Research / E006'})
        raw = stream.getvalue()
        path = out / (tag + '.svg')
        publish(path, raw, verify)
        if preview:
            fig.savefig(path.with_suffix('.png'), dpi=112)
        plt.close(fig)
        print(path, len(raw), sha(raw), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--preview', action='store_true')
    modes.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    render(args.preview, args.verify)

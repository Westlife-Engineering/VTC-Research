"""P33 CPU figures from the signed paired summaries."""
from argparse import ArgumentParser
from collections import Counter
import csv
from io import BytesIO
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

import plots6 as style
from common6 import DS, R, hashfile, load, require, sha
from plots6 import plt

OUT = Path(__file__).resolve().parent / 'results'
RECEIPT = R / 'extension/tri_everywhere/paired_summary.json'
RECEIPT_SHA = '986ccb33b8852545ae76ddfa005640f72c1036c4ef2123d91b0ad3f8dae64958'
PREVIEW = R / 'tmp/p33-charts-preview'
REPS = 2_000

DATASET_COLORS = (style.TEAL, style.INDIGO, style.GOLD)
SECTIONS = (
    ('all', 'P33 全部名义位置'),
    ('distinct_scores', 'P33 按三库分数去重'),
    ('drop_both', 'P33 产品单删仍有双余量'),
    ('P29c', 'P29c 前沿子样本'),
    ('P29-complete', 'P29 完整中点回放'),
)
SOURCE = '证据  E006 / P33 / results/paired'


def read_tables():
    require(hashfile(RECEIPT) == RECEIPT_SHA, 'P33 signed summary receipt')
    receipt = load(RECEIPT)
    require(receipt['phase'] == 'P33', 'P33 phase')
    tables = {}
    for key, signed in sorted(receipt['tables'].items()):
        path = OUT / 'paired' / f'{key}.csv'
        require(path.stat().st_size == signed['bytes'] and hashfile(path) == signed['sha256'],
                f'P33 input identity: {key}')
        with path.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        require(len(rows) == signed['rows'], f'P33 input row count: {key}')
        tables[key] = rows
    return receipt, tables


def series(tables, name):
    return [row for key, rows in tables.items()
            if key == name or key.startswith(name + '-') for row in rows]


def as_rate(wins):
    return float(wins) * 100 / REPS


def in_span(row, position):
    return int(row['first']) <= position <= int(row['last'])


def audit(receipt, t):
    panels = {row['sample']: row for row in t['panels']}
    full = panels['all']
    strict = t['strict']
    intervals = series(t, 'complete_intervals')
    historical = series(t, 'historical')
    majority = t['majority_intervals']
    safer = t['safer_intervals']
    thresholds = {int(row['strictly_over']): row for row in t['thresholds']
                  if row['sample'] == 'labels' and row['rule'] == 'best24'}
    strict_ids = {int(row['position']) for row in strict}
    covered = {position for row in majority
               for position in range(int(row['first']), int(row['last']) + 1)}
    safe_ids = {position for row in safer
                for position in range(int(row['first']), int(row['last']) + 1)}
    require(receipt['full'] == int(full['positions']) == sum(int(r['size']) for r in intervals)
            == sum(int(r['positions']) for r in t['axes']) == int(thresholds[0]['passed']),
            'P33 population census')
    require(receipt['strict'] == len(strict) == len(strict_ids) == int(thresholds[1000]['passed'])
            and strict_ids == covered
            and safe_ids == {int(row['position']) for row in strict if int(row['drop_both'])}
            and len(safe_ids) == receipt['strict_drop_both'] == int(thresholds[1000]['drop_both']),
            'P33 majority and deletion census')
    require(all(int(row['minimum']) == min(int(row[f'{d}_best24']) for d in DS) > REPS // 2
                for row in strict)
            and receipt['peak'] == max(int(row['minimum']) for row in strict)
            and receipt['ties'] == len(t['observed_maxima']),
            'P33 minimum across three datasets')
    require(sum(int(r['size']) for r in intervals if int(r['strict'])) > len(strict)
            and sum(int(r['strict']) for r in intervals) == len(strict),
            'P33 complete and majority intervals')
    for scope in ('P29c', 'P29-first', 'P29-complete'):
        signed = receipt['history'][scope]
        rows = [row for row in historical if row['scope'] == scope]
        locations = {int(row['p33_index']) for row in rows}
        wins = {row['p33_index']: int(row['min_best24']) for row in rows}
        panel = panels[scope]
        require(len(rows) == signed['labels'] and len(locations) == signed['locations']
                == int(panel['positions'])
                and max(wins.values()) == int(panel['best_min'])
                and sum(score == REPS // 2 for score in wins.values()) == int(panel['at_half'])
                and locations & strict_ids == {int(k) for k, score in wins.items() if score > REPS // 2},
                f'P33 historical join: {scope}')
    return panels, thresholds


def axes(fig, bounds, title, grid):
    ax = fig.add_axes(bounds)
    ax.set_title(title, loc='left', pad=10, fontsize=12.5, fontweight='bold')
    ax.tick_params(axis='both', length=0, pad=5, labelsize=9)
    ax.grid(axis=grid)
    return ax


def heading(fig, text, detail):
    fig.text(.06, .934, text, color=style.INK, fontsize=20, fontweight='bold')
    fig.text(.06, .887, detail, color=style.MUTE, fontsize=10.7)


def note(fig, y, text):
    fig.text(.06, y, text, color=style.MUTE, fontsize=9.25)


def threshold_panel(fig, thresholds):
    ax = axes(fig, [.085, .465, .475, .325], '保持率门槛与通过位置数', 'y')
    ax.set_yscale('symlog', linthresh=1, linscale=.65)
    ax.set_yticks([0, 1, 10, 100, 1_000, 10_000, 100_000, 1_000_000],
                  ['0', '1', '10', '100', '1 千', '1 万', '10 万', '100 万'])
    ax.set_ylim(-.15, 3_000_000)
    ax.set_xlim(29, 52.6)
    ax.set_xticks([30, 35, 40, 45, 50], ['30%', '35%', '40%', '45%', '50%'])
    ax.set_xlabel('三库最低保持率须严格超过的门槛', labelpad=5)
    ax.set_ylabel('位置数（1 以上为对数刻度）', labelpad=7)
    seq = [r for k, r in sorted(thresholds.items()) if 600 <= k <= 1010]
    x = [as_rate(row['strictly_over']) for row in seq]
    for col, label, color, marker in (
        ('passed', '全部名义位置', style.INDIGO, 'o'),
        ('drop_both', '产品单删仍有双余量', style.TEAL, 's'),
    ):
        y = [int(row[col]) for row in seq]
        # Dots are tabulated floors. Straight segments only connect those measured points.
        ax.plot(x, y, color=color, marker=marker, ms=3.9, lw=1.6, label=label)
        value = int(thresholds[1000][col])
        ax.annotate(f'{value:,}', (50, value), xytext=(7, 5 if col == 'passed' else -3),
                    textcoords='offset points', color=color, weight='bold', fontsize=10)
    ax.axvline(50, lw=.8, color=style.MUTE, ls='--', zorder=0)
    ax.legend(loc='upper right', bbox_to_anchor=(.86, 1.0), frameon=False, fontsize=9,
              borderaxespad=.45, handletextpad=.6)
    ax.annotate('0', (50.5, 0), xytext=(9, 1), textcoords='offset points', fontsize=8.5,
                color=style.MUTE)


def bottleneck_panel(fig, full, strict):
    ax = axes(fig, [.633, .465, .307, .325], '最低库与各库单独过半数', 'x')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    cols = (.32, .61, .88)
    headers = ('全量中为最低', '全量各库过半', '20 个过半位置\n中为最低')
    for x, label in zip(cols, headers, strict=True):
        ax.text(x, .88, label, ha='center', va='center', color=style.MUTE, fontsize=8.8)
    for i, (d, color) in enumerate(zip(DS, DATASET_COLORS, strict=True)):
        y = .68 - i * .185
        ax.axhspan(y - .07, y + .07, color=style.LIGHT, lw=0)
        count = sum(row[f'{d}_best24'] == row['minimum'] for row in strict)
        minimum_share = int(full[f'{d}_minimum_incl_ties']) / int(full['positions'])
        values = (f'{minimum_share:.2%}', f'{int(full[f"{d}_strict"]):,}', str(count))
        ax.text(.021, y, d, color=color, ha='left', va='center', weight='bold', fontsize=10)
        for x, val in zip(cols, values, strict=True):
            ax.text(x, y, val, ha='center', va='center', fontsize=10)
    ax.text(.02, .075, '并列最低时，每个并列库均计入。', color=style.MUTE, fontsize=9)


def comparison_panel(fig, panels):
    ax = axes(fig, [.06, .142, .88, .225], '全量、单删余量与历史子样本', 'x')
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    cols = (.34, .495, .61, .73, .845, .95)
    labels = ('位置数', '中位数', '第 90 百分位', '最高保持率', '恰好 50%', '严格过半')
    for x, label in zip(cols, labels, strict=True):
        ax.text(x, .93, label, ha='center', va='center', color=style.MUTE, fontsize=9.6)
    for i, (key, label) in enumerate(SECTIONS):
        row = panels[key]
        y = .745 - i * .167
        if i % 2 == 0:
            ax.axhspan(y - .074, y + .074, color=style.LIGHT, lw=0)
        ax.text(.015, y, label, ha='left', va='center', fontsize=9.8)
        values = (f'{int(row["positions"]):,}',
                  *(f'{as_rate(row[k]):.2f}%' for k in ('median_min', 'p90_min', 'best_min')),
                  f'{int(row["at_half"]):,}', f'{int(row["strict"]):,}')
        for j, (x, val) in enumerate(zip(cols, values, strict=True)):
            accent = j in (3, 5) and key in ('all', 'P29c')
            ax.text(x, y, val, ha='center', va='center', fontsize=9.8,
                    weight='bold' if accent else 'normal',
                    color=style.INDIGO if accent else style.INK)


def distribution(t, panels, thresholds):
    full = panels['all']
    fig = plt.figure(figsize=(13.4, 8.5))
    heading(fig, 'P33 · 三库整体保持率',
            f'P29 完整检查通过的 {int(full["positions"]):,} 个名义位置，每库独立统计 {REPS:,} 次同批成对重抽，对照共 24 项')
    threshold_panel(fig, thresholds)
    bottleneck_panel(fig, full, t['strict'])
    comparison_panel(fig, panels)
    note(fig, .091, '保持率取三库胜次比例的最小值。每库按产品和标签整组重抽并重新校准，同次须赢全部 24 项对照。')
    note(fig, .063, 'VisA、MVTec 须微小检出更多、误报不增且宏 AUROC 不降。KSDD2 须 AP 更高。双余量指 27 次产品单删后均仍至少多检 2、少报 1。')
    note(fig, .034, '同一批样本上的探索性结果。' + '  ' + SOURCE + ' / thresholds.csv、panels.csv、strict.csv')
    return fig


def interval_census(fig, spans):
    ax = axes(fig, [.093, .527, .346, .257], f'{len(spans):,} 个完整连续段的长度', 'x')
    edges = [1, 2, 10, 100, 1_000]
    sizes = [int(r['size']) for r in spans]
    bands = np.searchsorted(edges, sizes, side='right') - 1
    counts = Counter(bands)
    for i in range(len(edges)):
        ax.hlines(i, 1, counts[i], color=style.INDIGO, lw=6, alpha=.27)
        ax.scatter(counts[i], i, color=style.INDIGO, s=24)
        ax.annotate(f'{counts[i]:,}', (counts[i], i), xytext=(7, 0), textcoords='offset points',
                    va='center', fontsize=9, color=style.INDIGO)
    ax.set_xscale('log')
    ax.set_xlim(1, 130_000)
    ax.set_ylim(4.55, -.55)
    ax.set_yticks(range(5), ('1', '2–9', '10–99', '100–999', '≥1,000'))
    ax.set_xticks([1, 10, 100, 1_000, 10_000, 100_000])
    ax.minorticks_off()
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:,.0f}'))
    ax.set_xlabel('段数（对数刻度）', labelpad=4)
    ax.set_ylabel('段长度（位置数）', labelpad=9)


def winning_line(fig, parent, majority, safer):
    ax = axes(fig, [.55, .527, .39, .257], '唯一包含三库过半位置的完整段', 'x')
    ax.set_xlim(int(parent['first_state']) - 15, int(parent['last_state']) + 14)
    ax.set_ylim(-.28, 2.6)
    ax.set_yticks([])
    ax.set_xlabel('CP31 联合变点状态索引', labelpad=4)
    ax.text(.015, .911, f'{parent["cell"]} · {parent["trial"]} · 集中侧',
            transform=ax.transAxes, fontsize=10, color=style.MUTE)
    for y, rows, color in ((1.68, [parent], style.MUTE),
                           (1.00, majority, style.INDIGO), (.32, safer, style.TEAL)):
        for row in rows:
            lo, hi = int(row['first_state']), int(row['last_state'])
            ax.hlines(y, lo - .5, hi + .5, color=color, lw=6, zorder=3)
            ax.annotate(row['size'], ((lo + hi) / 2, y), xytext=(0, 7),
                        textcoords='offset points', ha='center', color=color, fontsize=9.5,
                        weight='bold')
    labels = ((style.MUTE, '通过 P29 完整检查'), (style.INDIGO, '三库均过半'),
              (style.TEAL, '过半且产品单删仍有双余量'))
    handles = [Line2D([], [], color=color, lw=4, label=label) for color, label in labels]
    ax.legend(handles=handles, ncol=1, loc='center left', bbox_to_anchor=(.007, .39),
              frameon=False, fontsize=8.3, handlelength=1.15, labelspacing=.68)


def zoom(fig, strict, majority, safer, old):
    ax = axes(fig, [.084, .20, .856, .207], '两段过半位置与 P29c 恰好一半的三个位置', 'y')
    included = {int(r['position']) for r in strict if int(r['drop_both'])}
    min_state = min(int(row['state']) for row in strict)
    max_state = max(int(row['state']) for row in strict)
    ax.set_xlim(min_state - 7, max_state + 12)
    ax.set_ylim(49.975, 50.188)
    ax.set_yticks([50, 50.05, 50.10, 50.15], ['50.00%', '50.05%', '50.10%', '50.15%'])
    ax.set_xlabel('同一配置的 CP31 联合变点状态索引（放大）', labelpad=6)
    ax.axhline(50, color=style.MUTE, ls='--', lw=1)
    for rows, color in ((majority, style.LIGHT), (safer, style.SEA)):
        for row in rows:
            ax.axvspan(int(row['first_state']) - .5, int(row['last_state']) + .5, color=color)
    for predicate, color, marker in ((True, style.TEAL, 's'), (False, style.INDIGO, 'o')):
        rows = [r for r in strict if (int(r['position']) in included) == predicate]
        ax.scatter([int(r['state']) for r in rows], [as_rate(r['minimum']) for r in rows],
                   marker=marker, color=color, zorder=3, s=23)
    ax.scatter([int(r['state']) for r in old], [as_rate(r['min_best24']) for r in old],
               facecolors='white', edgecolors=style.ORANGE, marker='D', linewidths=1.1, s=25, zorder=4)
    ax.annotate('P29c：3 个位置恰好 50.00%', (int(old[-1]['state']), 50.0),
                xytext=(19, 8), textcoords='offset points', color=style.ORANGE, fontsize=9.6,
                arrowprops={'arrowstyle': '-', 'lw': .75, 'color': style.ORANGE})
    ax.annotate(f'最高 {as_rate(max(int(r["minimum"]) for r in strict)):.2f}%',
                (max_state, max(as_rate(r['minimum']) for r in strict)),
                xytext=(-2, 10), textcoords='offset points', ha='right',
                color=style.INDIGO, fontsize=9.6, weight='bold')


def continuity(t, panels):
    spans = series(t, 'complete_intervals')
    majority = t['majority_intervals']
    safer = t['safer_intervals']
    strict = t['strict']
    hits = [r for r in spans if int(r['strict'])]
    require(len(hits) == 1, 'unique complete parent')
    parent = hits[0]
    old = [r for r in series(t, 'historical')
           if r['scope'] == 'P29c' and int(r['min_best24']) == REPS // 2]
    require(all(in_span(parent, int(r['p33_index'])) for r in old)
            and len(old) == int(panels['P29c']['at_half']), 'P29c local 50% positions')
    fig = plt.figure(figsize=(13.4, 8.5))
    full = panels['all']
    heading(fig, 'P33 · 完整通过的连续段与三库过半的连续段',
            f'{int(full["positions"]):,} 个名义位置中 {int(full["strict"]):,} 个严格过半'
            f'（按三库分数去重后 {int(full["distinct_strict"]):,} 个），分布在 {len(majority)} 段')
    interval_census(fig, spans)
    winning_line(fig, parent, majority, safer)
    zoom(fig, strict, majority, safer, old)
    note(fig, .109, '完整检查包括原始和归并读数、报警余量、等 5% 微小召回与 27 次产品单删。双余量要求每次单删后均至少多检 2、少报 1。')
    note(fig, .084, '同一 H × CP、三动作与侧别内按相邻变点划段。状态索引等距，实际 CP31 阈值间距可不同。')
    note(fig, .059, '各库整组重抽 2,000 次并重新校准，同次须赢 24 项对照。三库最低保持率取三个胜次比例的最小值，50% 对应 1,000 次。')
    note(fig, .034, SOURCE + ' / complete_intervals-*.csv、majority_intervals.csv、safer_intervals.csv、historical-*.csv、strict.csv')
    return fig


def save(verify, preview):
    receipt, tables = read_tables()
    panels, thresholds = audit(receipt, tables)
    style.configure()
    for name, title, fig in (
        ('retention-distribution', 'P33 三库整体保持率', distribution(tables, panels, thresholds)),
        ('retention-continuity', 'P33 完整通过与三库过半的连续段', continuity(tables, panels)),
    ):
        stream = BytesIO()
        fig.savefig(stream, format='svg',
                    metadata={'Date': None, 'Title': title, 'Creator': 'VTC Research / E006'})
        raw = stream.getvalue()
        dest = (PREVIEW if preview else OUT) / f'{name}.svg'
        if preview:
            PREVIEW.mkdir(parents=True, exist_ok=True)
            fig.savefig(dest.with_suffix('.png'), dpi=104)
            dest.write_bytes(raw)
        elif verify or dest.exists():
            require(dest.read_bytes() == raw, f'P33 figure drift: {name}')
        else:
            with dest.open('xb') as stream:
                stream.write(raw)
        plt.close(fig)
        print(dest, sha(raw), len(raw), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group()
    action.add_argument('--verify', action='store_true')
    action.add_argument('--preview', action='store_true')
    args = cli.parse_args()
    save(args.verify, args.preview)

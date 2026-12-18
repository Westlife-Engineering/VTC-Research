"""Draw P31 summaries from the accepted panorama and paired replay CSVs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from io import BytesIO, StringIO
from itertools import groupby
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import plots6 as style
from plots6 import plt
from common6 import R, hashfile, load, require, sha

OUT = Path(__file__).resolve().parent / 'results'
ROOT = R / 'extension/risk_crossing'
PREVIEW = R / 'tmp/p31-charts-preview'
RECEIPTS = {
    'panorama': ('panorama/accepted.json', '9699297f39b5e0febcc615dfd929c023323225523dd7622d3695498c01db98e6'),
    'paired': ('paired_summary.json', 'be63a559dc38e4e7b8c94b7e206bebb3ab68670047d8489d41a754140edbc809'),
}
RISKS = ('MS0060', 'MS0296', 'MS0297', 'MS0298', 'MS0566', 'MS1339')
CPS = ('CP30', 'CP31')
GROUPS = tuple((risk, cp) for risk in RISKS for cp in CPS)
WINDOWS = ('ST', 'A5_side_1', 'A5_side_3', 'A5_side_5', 'W2', 'W2B')
NAMES = ('ST', 'A5 1×1', 'A5 3×3', 'A5 5×5', 'B=L', 'U=L')
COLORS = (style.MUTE, style.GOLD, style.TEAL, style.INDIGO, style.PURPLE, style.ORANGE)
COLUMNS = dict(zip(WINDOWS[:4], ('original', 'A5_1', 'A5_3', 'A5_5'), strict=True))
DATASETS = ('VisA', 'MVTec', 'KSDD2')
FULL = 'spare_iso_omit'
DELETE = 'drop_both'
DRAWS = 2000
MAJORITY = DRAWS // 2

REPLAY_NOTE = 'VisA、MVTec、KSDD2 每库 2,000 次配对重抽。先在同一次重抽内判定是否同时胜 24 项，再取三库胜出比例的最小值。'
WIN_NOTE = 'VisA 和 MVTec 要求微小检出更多、误报不增且宏 AUROC 不降，KSDD2 要求 AP 更高。'
CAUTION = '同一开发样本上的探索性扫描。参数位按名义配置计数，包含输出相同的配置。'
DELETE_NOTE = '单删余量要求 27 次对称产品单删后，每次微小检出至少多 2 张、误报至少少 1 张。'


def receipt(folder):
    name, expected = RECEIPTS[folder]
    path = ROOT / name
    require(hashfile(path) == expected, f'P31 receipt {folder}')
    return load(path)


def table(folder, key, seal):
    files = seal['tables']
    stems = [key] if key in files else sorted(k for k in files if k.startswith(key + '-'))
    require(bool(stems), f'P31 CSV listed {folder}/{key}')
    for stem in stems:
        spec = files[stem]
        path = OUT / folder / (stem + '.csv')
        data = path.read_bytes()
        require(len(data) == spec['bytes'] and sha(data) == spec['sha256'], f'P31 CSV hash {path}')
        rows = list(csv.DictReader(StringIO(data.decode('utf-8'))))
        require(len(rows) == spec['rows'], f'P31 CSV rows {path}')
        yield from rows


def category(row):
    return row['other'] if row['type'] == 'cross' else row['type']


def index_rows(rows, key):
    result = {}
    for row in rows:
        require(row[key] not in result, f'P31 unique {key}')
        result[row[key]] = row
    return result


def weakest(row):
    wins = tuple(int(row[d + '_best24']) for d in DATASETS)
    value = int(row['minimum'])
    require(0 <= min(wins) == value <= max(wins) <= DRAWS, 'P31 three-dataset minimum')
    return value


@dataclass(frozen=True)
class Span:
    axis: str
    arm: str
    first: int
    size: int
    left: float
    right: float
    low: int
    high: int
    mean: float
    delete: int

    @classmethod
    def read(cls, row):
        span = cls(
            row['axis'], row['arm'], int(row['first']), int(row['size']),
            float(row['left']), float(row['right']), int(row['min_wins']),
            int(row['max_wins']), float(row['mean_wins']), int(row[DELETE]),
        )
        require(
            np.isfinite([span.left, span.right]).all() and span.left < span.right
            and span.first + span.size - 1 == int(row['last'])
            and int(row['last_state']) - int(row['first_state']) + 1 == span.size
            and 0 <= span.delete <= span.size and 0 <= span.low <= span.mean <= span.high <= DRAWS,
            'P31 finite contiguous span',
        )
        return span


def spans(rows):
    return [Span.read(row) for row in rows]


class Evidence:
    def __init__(self):
        paired = receipt('paired')
        panorama = receipt('panorama')
        levels = tuple(panorama['z_levels'])

        self.axes = index_rows(table('paired', 'axes', paired), 'axis')
        self.arms = index_rows(table('paired', 'directions', paired), 'arm')
        self.complete = spans(table('paired', 'complete_intervals', paired))
        self.majority = spans(table('paired', 'majority_intervals', paired))
        self.strong = index_rows(table('paired', 'strict', paired), 'position')
        self.fractions = defaultdict(list)
        self.fixed_counts = Counter()
        self.levels = levels
        self.total = paired['full']
        self.majority_total = paired['strict']
        self.majority_delete = paired['strict_drop_both']

        require(
            Counter((a['risk'], a['cp']) for a in self.axes.values()) == dict.fromkeys(GROUPS, 56)
            and Counter(map(category, self.arms.values())) == dict(zip(WINDOWS, (100, 100, 100, 100, 100, 40)))
            and set(self.axes) == set(panorama['axes']),
            'P31 parameter grid',
        )

        interval_counts, deletes, mean_numerators = Counter(), Counter(), Counter()
        next_point = 0
        for span in self.complete:
            key = self.group(span.axis, category(self.arms[span.arm]))
            require(span.first == next_point, 'P31 complete span partition')
            next_point += span.size
            interval_counts[span.axis, key[-1]] += span.size
            deletes[span.axis, key[-1]] += span.delete
            mean_numerators[key] += span.mean * span.size
        require(
            next_point == paired['full'] == panorama['pass_states'][FULL]
            and sum(deletes.values()) == panorama['pass_states'][DELETE]
            and all(sum(interval_counts[a, w] for w in WINDOWS) == int(r['positions']) for a, r in self.axes.items()),
            'P31 complete replay coverage',
        )
        continuous = {(r['axis'], r['rule']): r for r in table('panorama', 'crossing_axes', panorama)
                      if r['rule'] in (FULL, DELETE)}
        require(set(continuous) == {(a, k) for a in self.axes for k in (FULL, DELETE)}, 'P31 crossed scan coverage')
        for axis in self.axes:
            for window, col in COLUMNS.items():
                require(
                    interval_counts[axis, window] == int(continuous[axis, FULL][col])
                    and deletes[axis, window] == int(continuous[axis, DELETE][col]),
                    'P31 continuous scan and replay agree',
                )

        self.replayed, self.deleted, self.majorities = Counter(), Counter(), Counter()
        for axis in self.axes:
            for window in WINDOWS:
                key = self.group(axis, window)
                self.replayed[key] += interval_counts[axis, window]
                self.deleted[key] += deletes[axis, window]
        self.mean_wins = {k: mean_numerators[k] / n for k, n in self.replayed.items() if n}

        seen = set()
        for span in self.majority:
            wins, drops = [], []
            for i in range(span.first, span.first + span.size):
                row = self.strong[str(i)]
                require(row['axis'] == span.axis and row['arm'] == span.arm and i not in seen, 'P31 majority interval identity')
                seen.add(i)
                wins.append(weakest(row))
                drops.append(int(row[DELETE]))
            require(
                float(self.strong[str(span.first)]['left']) == span.left
                and float(self.strong[str(span.first + span.size - 1)]['right']) == span.right
                and MAJORITY < min(wins) == span.low and max(wins) == span.high
                and np.isclose(np.mean(wins), span.mean, rtol=0, atol=1e-10) and sum(drops) == span.delete,
                'P31 majority interval values',
            )
            self.majorities[self.group(span.axis, category(self.arms[span.arm]))] += span.size
        require(
            len(seen) == len(self.strong) == self.majority_total
            and sum(span.delete for span in self.majority) == self.majority_delete,
            'P31 complete majority coverage',
        )

        fixed = {(r['axis'], float(r['z']), r['rule']): r
                 for r in table('panorama', 'crossing_axes_fixed', panorama) if r['rule'] in (FULL, DELETE)}
        require(
            set(fixed) == {(a, z, k) for a in self.axes for z in levels for k in (FULL, DELETE)},
            'P31 registered scan coverage',
        )
        for row in table('paired', 'registered', paired):
            key = row['axis'], float(row['registered']), category(row)
            require(key[1] in levels and key[-1] == category(self.arms[row['arm']]), 'P31 registered setting')
            self.fractions[key[1], key[2]].append(weakest(row) / DRAWS)
            self.fixed_counts[key + (FULL,)] += 1
            self.fixed_counts[key + (DELETE,)] += int(row[DELETE])
        for (axis, z, rule), row in fixed.items():
            for window, col in COLUMNS.items():
                require(self.fixed_counts[axis, z, window, rule] == int(row[col]), 'P31 fixed scan and replay agree')

    def group(self, axis, window):
        fields = self.axes[axis]
        return fields['risk'], fields['cp'], window

    def counts(self, z, window, rule):
        return sum(self.fixed_counts[a, z, window, rule] for a in self.axes)


def heading(fig, title, subtitle):
    style.heading(fig, title, subtitle, width=.052)


def chart_note(fig, y, note):
    fig.text(.052, y, note, fontsize=8.8, color=style.MUTE)


def fixed_thresholds(evidence):
    fig, axes = plt.subplots(2, 4, figsize=(14, 8), sharey='row')
    fig.subplots_adjust(left=.076, right=.974, top=.794, bottom=.225, hspace=.69, wspace=.21)
    heading(fig, '固定风险阈值下的三库表现', 'E006 / P31　　192 个视觉 token　　6 种风险 × 2 种 CP × 56 种集中度切法')
    fig.legend(
        handles=[Line2D([], [], color=style.INK, lw=1.7, marker='o', label='完整通过'),
                 Line2D([], [], color=style.INK, lw=1.45, ls='--', marker='s', label='单删后仍有余量')],
        loc='upper left', bbox_to_anchor=(.046, .876), ncol=2, frameon=False, fontsize=9.6,
    )
    levels = np.asarray(evidence.levels)
    # Use the same numeric scale for every window. Only the lower row zooms.
    zoom = levels[(1 <= levels) & (levels <= 1.5)]
    ticks = [0, .5, 1, 1.5, 2, 2.5, 3]
    top = max(evidence.counts(z, w, FULL) for w in WINDOWS[:4] for z in levels)
    for i, (w, label, color) in enumerate(zip(WINDOWS[:4], NAMES[:4], COLORS[:4], strict=True)):
        count, rates = axes[:, i]
        count.set_title(label, fontsize=12, color=color, fontweight='bold', pad=10)
        count.grid(axis='y')
        for rule, marker, line in ((FULL, 'o', '-'), (DELETE, 's', '--')):
            count.plot(levels, [evidence.counts(z, w, rule) for z in levels], color=color,
                       marker=marker, ls=line, lw=1.7, ms=4, mfc='white' if rule == DELETE else color)
        count.set(xlim=(-.10, 3.1), ylim=(-.042 * top, 1.08 * top), xticks=ticks,
                  xlabel='风险阈值 t')
        rates.set_title('通过点的重抽中位数与全距', fontsize=10, pad=8)
        rates.grid(axis='y')
        rates.axhline(.5, color=style.MUTE, ls='--', lw=.8)
        mid = np.full(len(zoom), np.nan)
        for j, z in enumerate(zoom):
            values = evidence.fractions[z, w]
            if values:
                mid[j] = np.median(values)
                rates.vlines(z, min(values), max(values), color=color, alpha=.65, lw=1.8)
        rates.plot(zoom, mid, marker='o', color=color, lw=1.65, ms=4.7)
        rates.set(xlim=(.96, 1.54), ylim=(0, .60), xticks=zoom, xlabel='风险阈值 t（局部放大）')
        rates.set_xticklabels([f'{z:g}' for z in zoom])
        rates.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0, 0].set_ylabel('通过的参数位数')
    axes[1, 0].set_ylabel('最弱库同时胜 24 项的比例')
    chart_note(fig, .138, 'ST 保留原异常分，A5 按位置用局部窗口标准化。每个窗口在每个阈值比较 67,200 个参数位。')
    chart_note(fig, .113, '完整通过叠加原分胜 24 项、12 种读分、报警余量、同误报召回及单删判据。' + DELETE_NOTE)
    chart_note(fig, .088, '重抽覆盖完整通过点。空位表示没有完整通过点。连线仅连接预设阈值处的读数。')
    chart_note(fig, .063, REPLAY_NOTE)
    chart_note(fig, .038, WIN_NOTE)
    chart_note(fig, .013, '数据源　panorama/crossing_axes_fixed-*.csv、paired/registered.csv　　' + CAUTION)
    return fig


def panorama_matrix(evidence):
    fig = plt.figure(figsize=(16, 8.4))
    heading(fig, '六种风险与两种集中度下的完整通过、单删和重抽',
            'E006 / P31　　连续风险阈值扫描　　保留两种集中度方向和两种二动作退化')
    columns = [(risk, cp, w) for risk, cp in GROUPS for w in WINDOWS]
    full = np.asarray([evidence.replayed[k] for k in columns]).reshape(len(GROUPS), len(WINDOWS))
    delete = np.asarray([evidence.deleted[k] for k in columns]).reshape(full.shape)
    means = np.asarray([evidence.mean_wins.get(k, np.nan) / DRAWS for k in columns]).reshape(full.shape)
    majorities = np.asarray([evidence.majorities[k] for k in columns]).reshape(full.shape)
    count_norm = LogNorm(1, full.max())
    rate_norm = Normalize(0, .60)
    maps = [plt.get_cmap('Blues').copy(), plt.get_cmap('Blues').copy(), plt.get_cmap('BuGn').copy()]
    descriptions = ('完整通过参数位数', '单删后仍有余量的参数位数', '最弱库重抽胜出比例的均值')
    for j, (matrix, title, norm, cmap) in enumerate(zip(
            (full, delete, means), descriptions, (count_norm, count_norm, rate_norm), maps, strict=True)):
        ax = fig.add_axes([.108 + j * .29, .25, .274, .565])
        cmap.set_bad(style.LIGHT)
        values = np.ma.masked_where(matrix <= 0, matrix) if j < 2 else np.ma.masked_invalid(matrix)
        im = ax.imshow(values, aspect='auto', cmap=cmap, norm=norm, interpolation='nearest')
        ax.set_title(title, loc='left', fontsize=11.5, fontweight='bold', pad=11)
        ax.set_xticks(np.arange(len(WINDOWS)), NAMES, fontsize=8.8)
        labels = [f'{risk}  ·  {cp}' for risk, cp in GROUPS]
        ax.set_yticks(np.arange(len(GROUPS)), labels if j == 0 else [''] * len(labels), fontsize=9)
        for end in np.arange(1.5, len(GROUPS), 2):
            ax.axhline(end, color='white', lw=1.6)
        ax.axvline(3.5, color='white', lw=2.1)
        for y, x in np.ndindex(full.shape):
            v = matrix[y, x]
            if j < 2:
                text = f'{int(v):,}'
            else:
                text = f'{v:.1%}\n{majorities[y, x]:,} 位' if np.isfinite(v) else '–'
            color = 'white' if np.isfinite(v) and norm(v) > .69 else style.INK
            ax.text(x, y, text, ha='center', va='center', fontsize=8.1, color=color)
        if j == 1:
            bar = fig.colorbar(im, cax=fig.add_axes([.288, .183, .247, .013]), orientation='horizontal',
                               ticks=[1, 10, 100, 1000, 10000])
            bar.ax.set_xticklabels(['1', '10', '100', '1,000', '10,000'])
            bar.ax.set_title('前两组共用计数色阶', fontsize=8.5, color=style.MUTE)
        elif j == 2:
            bar = fig.colorbar(im, cax=fig.add_axes([.699, .183, .235, .013]), orientation='horizontal',
                               ticks=[0, .15, .3, .45, .6], format=PercentFormatter(1))
            bar.ax.set_title('上行为均值，下行为严格超过 50% 的位数', fontsize=8.5, color=style.MUTE)
    chart_note(fig, .128, '每行有 56 种集中度切法。ST 与各 A5 窗口各 100 个方向。二动作对照 B=L 有 100 个方向，U=L 有 40 个方向。')
    chart_note(fig, .105, 'ST 保留原异常分，A5 按位置用局部窗口标准化。B 与 U 为高风险两侧，L 为低风险。')
    chart_note(fig, .082, f'完整通过 {evidence.total:,} 位。右栏以各格完整通过位为分母。' + DELETE_NOTE)
    chart_note(fig, .059, REPLAY_NOTE)
    chart_note(fig, .036, WIN_NOTE)
    chart_note(fig, .013, '数据源　panorama/crossing_axes-*.csv、paired/complete_intervals.csv、paired/strict.csv　　' + CAUTION)
    return fig


def width_and_retention(evidence):
    fig = plt.figure(figsize=(15.6, 9.1))
    heading(fig, '连续风险阈值的通过宽度与重抽胜出比例', 'E006 / P31　　192 个视觉 token　　所有完整通过区间与所有重抽过半区间')
    left = fig.add_axes([.083, .245, .342, .512])
    right = fig.add_axes([.641, .245, .321, .512])
    left.set_title('所有完整通过区间', loc='left', fontsize=12, fontweight='bold', pad=10)
    left.grid(axis='both')
    left.axhline(.50, color=style.MUTE, ls='--', lw=.85)
    for window, name, color in zip(WINDOWS, NAMES, COLORS, strict=True):
        spans_by_window = [s for s in evidence.complete if category(evidence.arms[s.arm]) == window]
        left.scatter([s.right - s.left for s in spans_by_window], [s.mean / DRAWS for s in spans_by_window],
                     color=color, s=8, alpha=.62, linewidths=0, label=name)
    left.set(xscale='log', ylim=(0, .60), xlabel='完整通过区间宽度（风险阈值右端减左端，对数轴）',
             ylabel='区间内最弱库胜出比例的均值')
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.legend(loc='lower left', bbox_to_anchor=(-.03, 1.08), ncol=3, frameon=False, fontsize=9.2,
                markerscale=1.6, handletextpad=.3)
    right.set_title('最弱库严格超过 50% 的全部区间', loc='left', fontsize=12, fontweight='bold', pad=10)
    right.grid(axis='x')
    norm = Normalize(.50, .55)
    labels, segments, rates, delete_segments = [], [], [], []
    grouped = sorted(evidence.majority, key=lambda s: (s.axis, s.arm, s.left))
    for y, span in enumerate(grouped):
        a = evidence.axes[span.axis]
        labels.append(f"{a['risk']} · {a['cp']} · {float(a['value']):.4f} · {span.arm}")
        points = (evidence.strong[str(i)] for i in range(span.first, span.first + span.size))
        for (victories, deleted), consecutive in groupby(points, key=lambda r: (weakest(r), int(r[DELETE]))):
            rows = list(consecutive)
            start, stop = float(rows[0]['left']), float(rows[-1]['right'])
            segments.append(((start, y), (stop, y)))
            rates.append(victories / DRAWS)
            if deleted:
                delete_segments.append(((start, y + .24), (stop, y + .24)))
    band = LineCollection(segments, cmap='viridis', norm=norm, linewidths=5, capstyle='butt')
    band.set_array(np.asarray(rates))
    right.add_collection(band)
    right.add_collection(LineCollection(delete_segments, colors=style.INK, linewidths=1.05, capstyle='butt'))
    right.autoscale_view()
    right.set(ylim=(len(labels) - .5, -.5), xlabel='风险阈值 t')
    right.set_yticks(range(len(labels)), labels, fontsize=8.2)
    strip = fig.add_axes([.674, .158, .252, .014])
    bar = fig.colorbar(band, cax=strip, orientation='horizontal',
                       ticks=[.50, .51, .52, .53, .54, .55], format=PercentFormatter(1))
    bar.ax.set_title('每个阈值处最弱库同时胜 24 项的比例', fontsize=8.4, color=style.MUTE)
    right.legend(
        handles=[Line2D([], [], color=style.INK, lw=1.05, label='单删后仍有余量')],
        loc='lower left', bbox_to_anchor=(-.027, 1.08), frameon=False, fontsize=9,
    )
    chart_note(fig, .117, f'左图每点为同一轴、同一方向的一个连续区间，共 {len(evidence.complete):,} 个。区间左开右闭，均值按区间内参数位等权计算。')
    chart_note(fig, .091, f'右图共 {len(evidence.majority)} 段、{evidence.majority_total:,} 位，其中 {evidence.majority_delete:,} 位单删后仍有 2 检 1 报余量。行标签依次为风险、CP、固定集中度阈值、方向。')
    chart_note(fig, .065, REPLAY_NOTE)
    chart_note(fig, .039, WIN_NOTE)
    chart_note(fig, .013, '数据源　paired/complete_intervals.csv、paired/majority_intervals.csv、paired/strict.csv　　' + CAUTION)
    return fig


def render(preview, verify):
    style.configure()
    evidence = Evidence()
    charts = (
        ('fixed-thresholds', fixed_thresholds),
        ('risk-panorama', panorama_matrix),
        ('threshold-widths', width_and_retention),
    )
    for name, chart in charts:
        fig = chart(evidence)
        buf = BytesIO()
        fig.savefig(buf, format='svg',
                    metadata={'Date': None, 'Creator': 'VTC Research / E006', 'Title': 'P31 | ' + name})
        raw = buf.getvalue()
        path = (PREVIEW if preview else OUT) / (name + '.svg')
        if preview:
            PREVIEW.mkdir(exist_ok=True, parents=True)
            fig.savefig(path.with_suffix('.png'), dpi=110)
            path.write_bytes(raw)
        elif verify or path.exists():
            require(path.read_bytes() == raw, f'P31 SVG drift {name}')
        else:
            with path.open('xb') as dest:
                dest.write(raw)
        print(path, len(raw), sha(raw), flush=True)
        plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preview', action='store_true')
    mode.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    render(args.preview, args.verify)

"""Render the two P35 SVGs from the signed structure-pressure summaries."""

from argparse import ArgumentParser
import csv
from io import BytesIO, StringIO
from math import isclose
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from common6 import DS, R, hashfile, load, require, sha
import plots6 as style
from plots6 import plt

OUT = Path(__file__).resolve().parent / 'results'
PREVIEW = R / 'tmp/p35-structure-charts-preview'
RECEIPT = R / 'extension/structure_pressure/summary/accepted.json'
ACCEPTED = '4d5580a51b7b023eda1326adbddcd2cb5c4a4cc1dbf00b7fa6b2da7985a4e9f4'
DRAWS = 2000
METHODS = (
    ('W', '双门策略'), ('W2', '分散回退至 L'), ('W2B', '集中回退至 L'),
    ('GU', '高风险合并为 U'), ('GB', '高风险合并为 B'), ('Rev', '集中与分散互换'),
    ('ST', '原始 A'), ('A1', '1×1 窗口'), ('A5', '5×5 窗口'),
    ('L', '固定低风险动作'), ('U', '固定集中动作'), ('B', '固定分散动作'),
    ('Bm', 'L 加分支均值差'), ('STm', '原始 A 加均值差'), ('A5m', '5×5 加均值差'),
    ('ST_cal', '相对 ST 只改校准'), ('ST_test', '相对 ST 只改测试'),
    ('A5_cal', '相对 5×5 只改校准'), ('A5_test', '相对 5×5 只改测试'),
)
JOINTS = (
    ('controls', '24 项原对照'), ('revert', '两种回退'), ('merge', '两种合并'),
    ('all_four', '回退与合并'), ('all_four_rev', '回退、合并与互换'),
    ('center', '只跟随正常均值'), ('four_and_center', '四项与正常均值'),
    ('neighbors', '1×1 与 5×5'), ('windows', '原始 A、1×1 与 5×5'),
    ('four_and_windows', '四项与三个窗口替代'),
    ('shifted_windows', '原始 A 与 5×5 加均值差'),
    ('constant', '三种固定动作'), ('gates_windows_center', '门控、窗口与均值替代'),
)
METRICS = (
    ('VisA', 'micro', '微小检出 ↑'), ('VisA', 'fp', '正常误报 ↓'),
    ('VisA', 'ranking', '宏 AUROC ↑'), ('MVTec', 'micro', '微小检出 ↑'),
    ('MVTec', 'fp', '正常误报 ↓'), ('MVTec', 'ranking', '宏 AUROC ↑'),
    ('KSDD2', 'ranking', 'AP ↑'),
)
CHANGES = (('test', '只改测试'), ('cal', '只改校准'), ('both', '共同改'))
PAGE = .047
HIGHLIGHT = '#e6f3ef'
PALE = '#f2f6f9'
RULE = '#cdd9e1'
HARM_BG = '#faeae3'
HARM_INK = '#973f25'
GOOD_INK = '#006e67'


def index(rows, fields):
    result = {tuple(r[k] for k in fields): r for r in rows}
    require(len(result) == len(rows), f'P35 distinct keys {fields}')
    return result


class Evidence:
    def __init__(self):
        require(hashfile(RECEIPT) == ACCEPTED, 'P35 accepted summary hash')
        self.stamp = load(RECEIPT)
        tables = self.stamp['tables']

        def read(name):
            raw = (OUT / (name + '.csv')).read_bytes()
            spec = tables[name]
            require(len(raw) == spec['bytes'] and sha(raw) == spec['sha256'], f'P35 CSV hash {name}')
            rows = list(csv.DictReader(StringIO(raw.decode('utf-8'))))
            require(len(rows) == spec['rows'], f'P35 CSV rows {name}')
            return rows

        self.roles = index(read('roles'), ('sample', 'role'))
        self.joint = index(read('joint'), ('sample', 'rule'))
        self.library = index(read('balanced'), ('sample', 'role', 'dataset'))
        self.parts = index(
            [r for name in sorted(tables) if name.startswith('components-') for r in read(name)],
            ('sample', 'dataset', 'scale', 'baseline', 'change', 'metric'),
        )
        require(tuple(self.stamp['spec']['datasets']) == DS, 'P35 dataset order')
        require(set(self.stamp['spec']['roles']) == {r for r, _ in METHODS}, 'P35 role coverage')
        require(set(self.stamp['spec']['joint']) == {r for r, _ in JOINTS}, 'P35 intersection coverage')
        self.n = self.stamp['paths']
        require(int(self.roles['labels', 'W']['n']) == self.stamp['positions'], 'P35 source positions')
        self.check()

    def check(self):
        primary = self.roles['routes', 'W']
        controls = self.joint['routes', 'controls']
        require(all(int(primary[k]) == self.n for k in ('n', 'raw', 'strict'))
                and int(controls['original']) == self.n, 'P35 W coverage')
        for field in ('low', 'median', 'mean', 'peak', 'strict'):
            require(primary[field] == controls[field], f'P35 W intersection {field}')
        for role, _ in METHODS:
            row = self.roles['routes', role]
            means = [self.library['routes', role, d] for d in DS]
            require(all(float(r['mean']) == float(r['vs24_mean']) for r in means), 'P35 role library means')
            require(int(row['n']) == self.n and all(int(r['n']) == self.n for r in means), 'P35 population')
            require(0 <= int(row['raw']) <= min(int(r['raw']) for r in means), 'P35 original intersection')
            require(0 <= int(row['strict']) <= min(int(r['strict']) for r in means), 'P35 threshold intersection')
            require(int(row['both_peak']) <= int(primary['peak']), 'P35 pair subset')
        for sample in ('routes', 'box297', 'box298'):
            for dataset, metric, _ in METRICS:
                for base in ('ST', 'A5'):
                    for mode in ('original', 'resampled'):
                        rows = [self.parts[sample, dataset, mode, base, c, metric] for c in
                                ('test', 'cal', 'both', 'interaction', 'center_shift', 'beyond_shift')]
                        n = self.roles[sample, 'W']['n']
                        require(all(r['n'] == n and int(r['increase']) + int(r['unchanged']) +
                                    int(r['decrease']) == int(n) for r in rows), 'P35 component population')
                        test, cal, both, extra, center, beyond = (float(r['mean']) for r in rows)
                        require(isclose(test + cal + extra, both, abs_tol=2e-12)
                                and isclose(center + beyond, both, abs_tol=2e-12), 'P35 component decomposition')
                        if metric == 'ranking':
                            require(cal == 0 and test == both, 'P35 calibration leaves ranking invariant')

    def delta(self, sample, dataset, mode, base, change, metric):
        value = float(self.parts[sample, dataset, mode, base, change, metric]['mean'])
        return 100 * value if metric == 'ranking' else value


def caption(fig, y, label, **kwargs):
    fig.text(PAGE, y, label, ha='left', va='center', color=style.MUTE, fontsize=9.2, **kwargs)


def empty_axes(fig, box, xlim, ylim):
    ax = fig.add_axes(box)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_axis_off()
    return ax


def cell(ax, x, y, value, *, color=style.INK, size=9.4, weight='normal', align='center'):
    ax.text(x, y, value, ha=align, va='center', fontsize=size, color=color, weight=weight)


def span(ax, x0, x1, y0, y1, color):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=color, edgecolor='none', zorder=0))


def number(count):
    return f'{int(count):,}'


def pct(count):
    return 100 * float(count) / DRAWS


def rate_scale(ax, track, row_count):
    left, right = track
    for level in (0, 25, 50):
        x = left + (right - left) * level / 60
        ax.vlines(x, -.53, row_count - .48, color=style.MUTE if level == 50 else style.GRIDLINE,
                  lw=.95 if level == 50 else .55, ls=(0, (3, 2)) if level == 50 else '-')
        cell(ax, x, -.91, f'{level}%', color=style.MUTE, size=8.0)


def range_cell(ax, y, row, track, labels, color, prefix=''):
    med, peak = (pct(row[prefix + k]) for k in ('median', 'peak'))
    left, right = track
    x, z = (left + (right - left) * v / 60 for v in (med, peak))
    require(left <= x <= z <= right, 'P35 rate range')
    ax.hlines(y, x, z, color=color, lw=1.25, alpha=.63, zorder=3)
    ax.scatter(z, y, s=29, marker='D', facecolors='white', edgecolors=color, linewidths=1.05, zorder=4)
    ax.scatter(x, y, s=11, facecolors=color, edgecolors='none', zorder=5)
    for col, value in zip(labels, (med, peak), strict=True):
        cell(ax, col, y, f'{value:.2f}', color=color if value > 50 else style.INK,
             weight='bold' if value > 50 else 'normal')


OWN_TRACK = (19.7, 31.0)
PAIR_TRACK = (75.0, 87.0)
OWN_LABELS = (33.3, 38.0)
PAIR_LABELS = (90.6, 96.0)
LIB_COLS = (44.6, 49.8, 55.0)
COUNT_COLS = (62.3, 69.2)


def table_header(ax, rows, paired):
    cell(ax, 0, -2.06, '策略与替代动作' if paired else 'W 同次胜出的对照组合',
         align='left', weight='bold', size=10.8)
    own = '策略自身对 24 项' if paired else '同次胜 24 项及该组对照'
    cell(ax, 28.6, -2.06, own, weight='bold', size=10.2)
    cell(ax, 49.8, -2.06, '各库平均保持率（%）', weight='bold', size=10)
    cell(ax, 65.6, -2.06, '三库判定（路线条数）', weight='bold', size=10)
    rate_scale(ax, OWN_TRACK, rows)
    for x, label in zip((*OWN_LABELS, *LIB_COLS, *COUNT_COLS),
                        ('中位', '峰值', *DS, '原样通过', '各库过半'), strict=True):
        cell(ax, x, -.91, label, color=style.MUTE, size=8.8)
    if paired:
        cell(ax, 86.0, -2.06, 'W 同次胜 24 项和该替代', weight='bold', size=10.2)
        rate_scale(ax, PAIR_TRACK, rows)
        for x, label in zip(PAIR_LABELS, ('中位', '峰值'), strict=True):
            cell(ax, x, -.91, label, color=style.MUTE, size=8.8)
    ax.hlines(-.52, 0, 99 if paired else 72.3, color=RULE, lw=.9)


def table_numbers(ax, y, row, lib, strong=False, joint=False):
    for x, mean in zip(LIB_COLS, lib, strict=True):
        rate = pct(mean)
        cell(ax, x, y, f'{rate:.2f}', color=style.TEAL if rate > 50 else style.MUTE)
    for x, field in zip(COUNT_COLS, ('original' if joint else 'raw', 'strict'), strict=True):
        value = int(row[field])
        cell(ax, x, y, number(value), weight='bold' if strong or (field == 'strict' and value) else 'normal',
             color=style.TEAL if field == 'strict' and value else (style.MUTE if not value else style.INK))


def robustness(evidence):
    fig = plt.figure(figsize=(15.6, 13.3))
    style.heading(fig, '3×3 双门策略经得起哪些替代？',
                  'E006 / P35　　结构压力测试　　每库 2,000 次配对重抽', width=PAGE)
    primary = evidence.roles['routes', 'W']
    alternative = evidence.roles['routes', 'A5_test']
    caption(fig, .917,
            f'全体去重动作路线 {number(evidence.n)} 条。W 全部在三库分别过半。'
            f' 5×5 只改测试侧为 3×3 后有 {number(alternative["strict"])} 条过半。')
    caption(fig, .896,
            f'W 对 24 项的最弱库保持率，中位 {pct(primary["median"]):.2f}%，峰值 {pct(primary["peak"]):.2f}%。')
    fig.legend(handles=[
        Line2D([], [], marker='o', color=style.TEAL, ls='', ms=4, label='路线中位'),
        Line2D([], [], marker='D', mfc='white', color=style.TEAL, ls='', ms=5, label='路线峰值'),
        Line2D([], [], color=style.MUTE, ls=(0, (3, 2)), lw=.9, label='50% 门槛'),
    ], loc='center right', bbox_to_anchor=(.958, .899), frameon=False, ncol=3,
        fontsize=9.3, columnspacing=1.3, handletextpad=.45)

    ax = empty_axes(fig, [PAGE, .452, .915, .420], (-.1, 100), (len(METHODS) - .39, -2.67))
    for y, (code, text) in enumerate(METHODS):
        if code in ('W', 'A5_test'):
            span(ax, 0, 99, y - .49, y + .49, HIGHLIGHT)
        elif y % 2 == 0:
            span(ax, 0, 99, y - .49, y + .49, PALE)
        if y in (1, 6, 9, 12, 15):
            ax.hlines(y - .50, 0, 99, color=RULE, lw=.75)
        row = evidence.roles['routes', code]
        cell(ax, 0, y, code, align='left', weight='bold')
        cell(ax, 6.6, y, text, color=style.MUTE, align='left', size=8.8)
        range_cell(ax, y, row, OWN_TRACK, OWN_LABELS, style.TEAL)
        table_numbers(ax, y, row, [evidence.library['routes', code, ds]['mean'] for ds in DS], code == 'W')
        if code == 'W':
            cell(ax, 86.0, y, '—', color=style.MUTE)
        else:
            range_cell(ax, y, row, PAIR_TRACK, PAIR_LABELS, style.INDIGO, 'both_')
    table_header(ax, len(METHODS), paired=True)

    ax = empty_axes(fig, [PAGE, .124, .915, .300], (-.1, 100), (len(JOINTS) - .38, -2.67))
    for y, (code, text) in enumerate(JOINTS):
        if code in ('controls', 'constant'):
            span(ax, 0, 72.3, y - .49, y + .49, HIGHLIGHT)
        elif y % 2 == 0:
            span(ax, 0, 72.3, y - .49, y + .49, PALE)
        row = evidence.joint['routes', code]
        cell(ax, 0, y, text, align='left', size=9.2)
        range_cell(ax, y, row, OWN_TRACK, OWN_LABELS, style.INDIGO)
        table_numbers(ax, y, row, [row[ds + '_mean'] for ds in DS], strong=code == 'controls', joint=True)
    table_header(ax, len(JOINTS), paired=False)

    for height, label in ((.397, '不同汇总口径下的 W'), (.219, '组内取同次交集')):
        fig.text(.744, height, label, color=style.INK, fontsize=10.6, weight='bold', va='center')
    fig.text(.744, .377, 'W 对 24 项的最弱库保持率', color=style.MUTE, fontsize=9.3, va='center')
    fig.text(.943, .352, '路线或标记数　　 中位 / 峰值', color=style.MUTE,
             ha='right', va='center', fontsize=8.7)
    for y, (sample, label) in enumerate((('labels', '参数标记'), ('routes', '去重动作路线'),
                                       ('score', 'W 读数去重'), ('strong', '两检一报子集'))):
        row = evidence.roles[sample, 'W']
        pos = .328 - .022 * y
        fig.text(.744, pos, label, color=style.MUTE, fontsize=9.4, va='center')
        fig.text(.943, pos, f'{number(row["n"])}　　{pct(row["median"]):.2f}% / {pct(row["peak"]):.2f}%',
                 color=style.INK, ha='right', va='center', fontsize=9.4)
    merged = evidence.joint['routes', 'all_four']
    constant = evidence.joint['routes', 'constant']
    fig.text(.744, .197, f'同时胜过回退与合并四项时，峰值 {pct(merged["peak"]):.2f}%。',
             color=style.MUTE, fontsize=9.2, va='center')
    fig.text(.744, .175, f'同时胜过三种固定动作时，有 {number(constant["strict"])} 条各库过半。',
             color=style.MUTE, fontsize=9.2, va='center')

    caption(fig, .098, '每条路线先在各库各自累计保持次数，再取三库最低比例。中位和峰值沿路线计算，各库均值保留各自的比例。')
    caption(fig, .077, '原样通过数取三库原样判据交集。各库过半数要求每库分别通过超过 1,000 次。W 的同次判据先在每库的同一次重抽内取交集。')
    caption(fig, .056, '对 24 项按指标取各自最强值。VisA、MVTec 要求微小检出严格增加、正常误报不增、宏 AUROC 不降。KSDD2 要求全正例 AP 严格增加。')
    caption(fig, .035, '两检一报子集要求 VisA 与 MVTec 各自单删任一产品后仍至少多检出 2 张、少误报 1 张。均值平移及单侧改变属于反事实诊断。')
    caption(fig, .014, '来源　roles.csv、balanced.csv、joint.csv。使用同一开发样本复查，未作独立检验。')
    return fig


def signed(value):
    if value == 0:
        return '0.00'
    precision = 3 if abs(value) < .005 else 2
    return f'{value:+.{precision}f}'.replace('-', '−')


def component_table(fig, evidence):
    ax = empty_axes(fig, [PAGE, .490, .914, .305], (-1.55, 7), (6.45, -2.51))
    cell(ax, -1.54, -2.20, '全体路线的平均变化', size=11.8, weight='bold', align='left')
    cell(ax, -1.54, -1.64, '替代起点', size=9.2, color=style.MUTE, align='left')
    for dataset, a, b in (('VisA', 0, 3), ('MVTec', 3, 6), ('KSDD2', 6, 7)):
        cell(ax, (a + b) / 2, -2.20, dataset, size=11.8, weight='bold')
        ax.hlines(-1.86, a + .07, b - .07, color=RULE, lw=.8)
    for col, (_, metric, label) in enumerate(METRICS):
        cell(ax, col + .5, -1.44, label, size=10.0, weight='bold')
        cell(ax, col + .5, -.99, '百分点' if metric == 'ranking' else '张', size=8.6, color=style.MUTE)
        for dx, name in ((.25, '原样'), (.75, '重抽')):
            cell(ax, col + dx, -.52, name, size=8.6, color=style.MUTE)
    for i, (base, label) in enumerate((('ST', 'ST · 原始 A'), ('A5', 'A5 · 5×5'))):
        for j, (change, action) in enumerate(CHANGES):
            row = i * 3 + j
            span(ax, -1.54, 7, row - .27, row + .55, PALE if j != 2 else '#e9f0f4')
            if j == 1:
                cell(ax, -1.52, row + .14, label, align='left', weight='bold', size=10.2)
            cell(ax, -.53, row + .14, action, align='left', weight='bold' if j == 2 else 'normal', size=9.4)
            for col, (dataset, metric, _) in enumerate(METRICS):
                for q, scale in enumerate(('original', 'resampled')):
                    value = evidence.delta('routes', dataset, scale, base, change, metric)
                    improved = -value if metric == 'fp' else value
                    bg, fg = ((HIGHLIGHT, GOOD_INK) if improved > 0 else
                              (HARM_BG, HARM_INK) if improved < 0 else (PALE, style.MUTE))
                    center = col + (.25 if q == 0 else .75)
                    span(ax, center - .225, center + .225, row - .24, row + .52, bg)
                    cell(ax, center, row + .14, signed(value), color=fg, size=10.1,
                         weight='bold' if j == 2 else 'normal')
    ax.hlines((-.315, 2.55, 5.58), -1.55, 7, color=RULE, lw=.8)
    for x in (0, 3, 6):
        ax.vlines(x, -.29, 5.55, color='white', lw=1.4)


CASES = (
    ('VisA', 'micro', 'ST', 'test', '只改测试 · 对 ST', '微小检出（张）', (-3, 7), (-3, 0, 3, 6)),
    ('VisA', 'micro', 'A5', 'cal', '只改校准 · 对 5×5', '微小检出（张）', (-3, 7), (-3, 0, 3, 6)),
    ('VisA', 'micro', 'A5', 'both', '共同改 · 对 5×5', '微小检出（张）', (-3, 7), (-3, 0, 3, 6)),
    ('VisA', 'fp', 'ST', 'cal', '只改校准 · 对 ST', '正常误报（张）', (-2.45, 1.65), (-2, -1, 0, 1)),
    ('KSDD2', 'ranking', 'ST', 'both', '共同改 · 对 ST', 'AP（百分点）', (-.16, .30), (-.1, 0, .1, .2)),
)


def window_components(evidence):
    fig = plt.figure(figsize=(15.6, 10.4))
    style.heading(fig, '3×3 改变了检出、误报与排序的哪一部分？',
                  'E006 / P35　　只替换分散高风险分支　　沿用每图原有动作路由', width=PAGE)
    caption(fig, .887, f'全体 {number(evidence.n)} 条去重路线。先做逐路线差值，再取平均。'
            '重抽差来自每条路线 2,000 次配对重抽。')
    fig.legend(handles=[Patch(facecolor=HIGHLIGHT, edgecolor='none', label='变化方向有利'),
                        Patch(facecolor=HARM_BG, edgecolor='none', label='变化方向不利')],
               loc='center right', bbox_to_anchor=(.966, .849), frameon=False, ncol=2,
               fontsize=9.5, handletextpad=.5, columnspacing=1.2)
    component_table(fig, evidence)

    fig.text(PAGE, .460, '全体均值与两个阈值子区', weight='bold', fontsize=12.1, va='center')
    marks = ('routes', 'box297', 'box298')
    scopes = ('全体', 'MS0297', 'MS0298')
    foot = '　'.join(f'{label} {number(evidence.roles[sample, "W"]["n"])} 条'
                     for sample, label in zip(marks, scopes, strict=True))
    caption(fig, .434, foot)
    fig.legend(handles=[
        Line2D([], [], color=style.INDIGO, marker='o', lw=1.6, ms=5, label='原样差'),
        Line2D([], [], color=style.TEAL, marker='D', mfc='white', lw=1.4, ms=5,
               ls=(0, (4, 2)), label='重抽平均差'),
    ], loc='center right', bbox_to_anchor=(.965, .454), frameon=False, ncol=2,
        fontsize=9.3, handletextpad=.5)
    grid = fig.add_gridspec(1, len(CASES), left=.087, right=.957, bottom=.187, top=.368, wspace=.34)
    for j, (dataset, metric, base, change, title, unit, limits, ticks) in enumerate(CASES):
        ax = fig.add_subplot(grid[0, j])
        ax.set_title(f'{title}\n{dataset} {unit}', fontsize=10.8, pad=11, loc='left', linespacing=1.6)
        ax.set_xlim(-.27, 2.27)
        ax.set_ylim(*limits)
        ax.set_xticks(range(3), scopes)
        ax.set_yticks(ticks, labels=[f'{x:g}'.replace('-', '−') for x in ticks])
        ax.tick_params(axis='both', labelsize=9, pad=5)
        ax.grid(axis='y')
        ax.axhline(0, color=style.MUTE, lw=1)
        for mode, color, marker, line in (('original', style.INDIGO, 'o', '-'),
                                         ('resampled', style.TEAL, 'D', (0, (4, 2)))):
            nums = [evidence.delta(sample, dataset, mode, base, change, metric) for sample in marks]
            ax.plot(range(3), nums, color=color, lw=1.5, marker=marker, ms=5.1, ls=line,
                    mfc='white' if mode == 'resampled' else color, mec=color, zorder=3)
            box = ax.get_position()
            for x, val in enumerate(nums):
                x_fig, _ = fig.transFigure.inverted().transform(ax.transData.transform((x, 0)))
                fig.text(x_fig, box.y0 - (.051 if mode == 'original' else .071), signed(val),
                         ha='center', va='center', color=color, fontsize=9)

    caption(fig, .084, '只改校准时，测试分数及其排序不变。VisA、MVTec 的排序量为产品均衡 AUROC，KSDD2 为全正例 AP。')
    caption(fig, .061, 'MS0297 宽区与 MS0298 峰值区使用 P34 的 RGD341 阈值矩形，按动作路线去重。子区均值与全体均值使用各自的路线分布。')
    caption(fig, .038, '来源　components-001.csv 至 components-003.csv。使用同一开发样本复查，未作独立检验。')
    return fig


def render(preview=False, verify=False):
    style.configure()
    evidence = Evidence()
    destination = PREVIEW if preview else OUT
    if preview:
        destination.mkdir(parents=True, exist_ok=True)
    for name, chart in (('structure-robustness', robustness), ('window-components', window_components)):
        fig = chart(evidence)
        with BytesIO() as stream:
            fig.savefig(stream, format='svg', metadata={
                'Date': None, 'Title': 'E006 / P35 · ' + name, 'Creator': 'VTC Research / E006',
            })
            raw = stream.getvalue()
        require(len(raw) < 5_000_000, f'P35 SVG exceeds 5 MB {name}')
        path = destination / (name + '.svg')
        if preview:
            path.write_bytes(raw)
            fig.savefig(path.with_suffix('.png'), dpi=110)
        elif verify or path.exists():
            require(path.read_bytes() == raw, f'P35 SVG drift {name}')
        else:
            with path.open('xb') as f:
                f.write(raw)
        plt.close(fig)
        print(path, len(raw), sha(raw), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preview', action='store_true', help='write SVG and PNG under the E006 scratch directory')
    mode.add_argument('--verify', action='store_true', help='check the exported SVG bytes without writing')
    args = parser.parse_args()
    render(args.preview, args.verify)

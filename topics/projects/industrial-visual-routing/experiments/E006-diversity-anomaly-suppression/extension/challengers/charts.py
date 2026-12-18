"""Render P5 publication tables as three deterministic Chinese report figures."""

import argparse
import csv
from math import isclose, isfinite
from pathlib import Path

import plots6 as style
from common6 import DS, R, require
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parent / 'results/evaluation'
PREVIEW = R / 'tmp/challengers'
AP = 'AP192'
ARMS = {
    'PA_mean5': '五近邻均匀投影',
    'PA_soft5': '五近邻软投影',
    'PA_image': '换最近整图',
    'PA_patch': '池化前乘权',
    'PA_local': '最近整图与池化前乘权',
    'DP_plain': '纯几何行列式',
    'DP_ap': '行列式加 AP 相关度',
    'DP_question': '行列式加问句相关度',
    'FL_plain': '纯视觉集合覆盖',
    'CA_only': '三层同格分排序',
    'CA_res': '同格分加残差多样性',
    'CA_rank': '同格分与联合扣分',
}
STRUCTURE = {
    ('PA_soft5', 'PA_mean5'): '软投影相对均匀投影',
    ('PA_local', 'PA_image'): '最近整图下前移乘法',
    ('PA_local', 'PA_patch'): '池化前乘权时换最近整图',
    ('FL_plain', 'DP_plain'): '纯集合覆盖相对纯行列式',
    ('DP_ap', 'DP_plain'): '行列式加入 AP 相关度',
    ('DP_question', 'DP_plain'): '行列式加入问句相关度',
    ('DP_question', 'DP_ap'): '问句相关度替换 AP 相关度',
    ('CA_res', 'X_RP_2_ZO'): '扣分关闭时换三层同格分',
    ('CA_rank', 'X_RP_2_FR'): '扣分开启时换三层同格分',
    ('CA_res', 'CA_only'): '同格混合选点相对直接排序',
    ('CA_rank', 'CA_res'): '同格分下联合开启 β 与 C',
    ('X_RP_2_FR', 'X_RP_2_ZO'): 'AP 分下联合开启 β 与 C',
}
INTERACTIONS = {
    'nearest_by_pool': ('换最近整图 × 池化前乘权', ('PA_local', 'PA_patch', 'PA_image', AP)),
    'cell_by_activation': ('换三层同格分 × 联合开启 β 与 C',
                           ('CA_rank', 'CA_res', 'X_RP_2_FR', 'X_RP_2_ZO')),
}
METRICS = {
    'micro_tp': ('微小检出', '张', 1, style.TEAL, 'micro'),
    'fp': ('正常误报', '张', 1, style.ORANGE, 'normal'),
    'tp': ('全阳性检出', '张', 1, style.BLUE, 'positive'),
    'auroc': ('宏 AUROC', '百分点', 100, style.INDIGO, None),
    'ap': ('宏 AP', '百分点', 100, style.PURPLE, None),
}
MECHANISM_METRICS = ('micro_tp', 'fp', 'auroc', 'ap')
PREFIXES = (32, 64, 192)
PREFIX_STYLE = ((style.GOLD, '^'), (style.BLUE, 's'), (style.TEAL, 'o'))
AREA_STYLE = (('more', '面积增加', '#1b8076'),
              ('same', '面积相同', '#9bacbb'),
              ('less', '面积减少', '#c46a3c'))
NAME = dict(VisA='VisA', MVTec='MVTec AD', KSDD2='KSDD2')
DRAWS = 2000


def read_index(path, *keys, dataset=None):
    require(path.is_file(), f'missing P5 publication table: {path}')
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        required = (*keys, *(('dataset',) if dataset else ()))
        require(set(required) <= set(columns) and len(columns) == len(set(columns)),
                f'{path}: invalid header')
        rows = {}
        for row in reader:
            require(None not in row and None not in row.values() and
                    (dataset is None or row['dataset'] == dataset), f'{path}: invalid row')
            key = row[keys[0]] if len(keys) == 1 else tuple(row[k] for k in keys)
            require(key not in rows, f'{path}: duplicate key {key}')
            rows[key] = row
    return rows


def number(row, key):
    value = float(row[key])
    require(isfinite(value), f'nonfinite {key}')
    return value


def count(row, key):
    value = number(row, key)
    require(value >= 0 and value.is_integer(), f'invalid count {key}: {value}')
    return int(value)


def same(left, right):
    return isclose(left, right, rel_tol=0, abs_tol=1.e-10)


class Evaluation:
    def __init__(self, root, dataset, inventory):
        self.dataset = dataset

        def read(name, *keys):
            return read_index(root / dataset / (name + '.csv'), *keys, dataset=dataset)

        self.quality = read('comparison', 'arm')
        self.pairs = read('pairs', 'group', 'arm', 'reference')
        self.families = read('families', 'group', 'metric')
        self.coverage = read('coverage', 'scope', 'arm', 'budget')
        self.interactions = read('interactions', 'contrast', 'metric')
        require(self.quality.keys() == inventory.keys() and len(self.pairs) == 156 and
                len(self.families) == 72 and len(self.coverage) == 138 and
                len(self.interactions) == 12, f'{dataset}: incomplete publication')
        reference = self.quality[AP]
        self.sizes = {k: count(reference, k) for k in ('micro', 'positive', 'normal')}
        require(0 < self.sizes['micro'] <= self.sizes['positive'] and self.sizes['normal'] > 0,
                f'{dataset}: invalid denominator')
        self.main = [self.pairs[AP, a, AP] for a in ARMS]
        self.structure = [self.pairs[('structure', *pair)] for pair in STRUCTURE]
        arms = {row[k] for row in self.main + self.structure for k in ('arm', 'reference')}
        for a in arms:
            q = self.quality[a]
            require(q['scope'] == inventory[a]['scope'] == 'single_host_192' and
                    count(q, 'tokens') == count(inventory[a], 'tokens') == 192 and
                    all(count(q, k) == v for k, v in self.sizes.items()),
                    f'{dataset}/{a}: incompatible endpoint')
            require(all(0 <= (count(q, key) if denom else number(q, key)) <=
                        (self.sizes[denom] if denom else 1)
                        for key, (_, _, _, _, denom) in METRICS.items()),
                    f'{dataset}/{a}: invalid point estimate')

        for group, rows, metrics in ((AP, self.main, METRICS),
                                      ('structure', self.structure, MECHANISM_METRICS)):
            for metric in metrics:
                sizes = self.families[group, metric]
                estimates = []
                for row in rows:
                    a, b = row['arm'], row['reference']
                    point = number(self.quality[a], metric) - number(self.quality[b], metric)
                    estimate = self.interval(row, metric + '_', sizes, point)
                    if group == AP:
                        require(same(number(self.quality[a], f'AP192_delta_{metric}'), point),
                                f'{dataset}/{a}/{metric}: AP192 point differs')
                    if METRICS[metric][-1]:
                        self.check_transition(row, metric, point)
                    estimates.append(estimate)
                self.check_family(sizes, estimates)

        for metric in MECHANISM_METRICS:
            sizes = self.families['interaction', metric]
            estimates = []
            for tag, (_, endpoints) in INTERACTIONS.items():
                row = self.interactions[tag, metric]
                weights = (1, -1, -1, 1)
                require(row['group'] == 'interaction' and count(row, 'family') == len(INTERACTIONS) and
                        tuple(row[f'arm_{i}'] for i in range(1, 5)) == endpoints and
                        tuple(number(row, f'weight_{i}') for i in range(1, 5)) == weights,
                        f'{dataset}/{tag}: wrong contrast')
                point = sum(w * number(self.quality[a], metric)
                            for a, w in zip(endpoints, weights, strict=True))
                estimates.append(self.interval(row, '', sizes, point))
            self.check_family(sizes, estimates)

        self.check_coverage()

    def interval(self, row, prefix, family, point):
        low, delta, high, radius = (number(row, prefix + k)
                                    for k in ('joint_low', 'delta', 'joint_high', 'radius'))
        valid = count(row, prefix + ('joint_valid' if prefix else 'valid'))
        require(same(point, delta) and low <= delta <= high and radius >= 0 and
                same(radius, number(family, 'radius')) and
                same(low, delta - radius) and same(high, delta + radius) and
                0 < valid == count(family, 'valid') <= DRAWS,
                f'{self.dataset}/{family["group"]}/{family["metric"]}: bad simultaneous interval')
        return low, delta, high

    def check_family(self, row, estimates):
        require(count(row, 'pairs') == len(estimates) and
                count(row, 'joint_positive') == sum(low > 0 for low, _, _ in estimates) and
                count(row, 'joint_negative') == sum(high < 0 for _, _, high in estimates),
                f'{self.dataset}/{row["group"]}/{row["metric"]}: family totals disagree')

    def check_transition(self, row, metric, point):
        a, b = row['arm'], row['reference']
        plus, minus, shared, neither = (count(row, f'{metric}_{k}')
                                        for k in ('plus', 'minus', 'shared', 'neither'))
        denom = self.sizes[METRICS[metric][-1]]
        require(plus + shared == count(self.quality[a], metric) and
                minus + shared == count(self.quality[b], metric) and
                plus - minus == point and plus + minus + shared + neither == denom,
                f'{self.dataset}/{a}/{b}/{metric}: unmatched image counts')

    def check_coverage(self):
        n = self.sizes['micro']
        for a in (AP, *ARMS):
            q = self.quality[a]
            previous = (0., 0, 0)
            for prefix in PREFIXES:
                row = self.coverage['micro', a, str(prefix)]
                area = number(row, 'mean_area')
                hit, full = count(row, 'hit'), count(row, 'all_cells')
                gain, loss = count(row, 'gain'), count(row, 'loss')
                tp = count(row, 'tp_at192')
                require(row['arm_scope'] == q['scope'] and count(row, 'images') == n and
                        previous[0] <= area + 1.e-10 and -1.e-10 <= area <= 1 + 1.e-10 and
                        previous[1] <= hit <= n and previous[2] <= full <= hit and
                        tp == count(q, 'micro_tp') and
                        (gain, loss) == tuple(count(q, f'micro_tp_{side}') for side in ('plus', 'minus')) and
                        gain - loss == tp - count(self.quality[AP], 'micro_tp') and
                        all(sum(count(row, f'{side}_{level}_at192') for level, _, _ in AREA_STYLE) ==
                            count(row, side) for side in ('gain', 'loss')),
                        f'{self.dataset}/{a}/{prefix}: coverage or transfers disagree')
                previous = area, hit, full


def read_evaluations(root):
    inventory = read_index(root / 'inventory.csv', 'arm')
    require(len(inventory) == 231 and {a for a, r in inventory.items() if r['source'] == 'P5'} ==
            ARMS.keys() and inventory[AP]['source'] == 'original', 'wrong P5 arm inventory')
    return [Evaluation(root, ds, inventory) for ds in DS]


def canvas(title, summary, source, synthetic, columns, *, width, height, left, ratios=None):
    fig, axes = plt.subplots(len(DS), columns, figsize=(width, height), squeeze=False,
                             gridspec_kw={'width_ratios': ratios})
    fig.subplots_adjust(left=left, right=.975, bottom=.95 / height, top=1 - 1.92 / height,
                        wspace=.18, hspace=.36)
    grade = '合成数据 · 仅供布局检查' if synthetic else '三库正式测试 · 探索性比较'
    style.heading(fig, title, f'E006    /    P5    /    {grade}', width=.026)
    fig.text(.026, 1 - 1.00 / height, summary, fontsize=10.5, color=style.MUTE, va='center')
    fig.text(.026, .15 / height, '表源  ' + source, fontsize=9, color=style.MUTE, va='bottom')
    return fig, axes


def section(fig, ax, dataset, subtitle):
    fig.text(.026, ax.get_position().y1 + .51 / fig.get_figheight(), f'{NAME[dataset]}    {subtitle}',
             weight='bold', fontsize=12, va='center')


def notes(fig, first, second):
    h = fig.get_figheight()
    fig.text(.026, .58 / h, first, fontsize=9.2, color=style.MUTE, va='bottom')
    fig.text(.026, .37 / h, second, fontsize=9.2, color=style.MUTE, va='bottom')


def rows(ax, labels, *, show_labels, contrast_at=None, baseline=False):
    y = np.arange(len(labels))
    for i in y:
        tint = style.LIGHT if i % 2 == 0 else 'white'
        if contrast_at is not None and i >= contrast_at:
            tint = '#f0ebf7'
        if baseline and i == 0:
            tint = style.SEA
        ax.axhspan(i - .49, i + .49, lw=0, color=tint, zorder=-1)
    ax.set_ylim(len(y) - .50, -.50)
    ax.set_yticks(y, labels if show_labels else [''] * len(y))
    ax.tick_params(axis='y', pad=8, labelsize=9.4)
    ax.tick_params(axis='x', pad=4, labelsize=9)
    ax.grid(axis='x')
    return y


def forest(ax, labels, values, metric, *, show_labels, contrast_at=None, exact=False):
    _, _, scale, color, _ = METRICS[metric]
    rows(ax, labels, show_labels=show_labels, contrast_at=contrast_at)
    low, point, high = scale * np.asarray(values).T
    min_x = min(float(low.min()), 0.)
    max_x = max(float(high.max()), 0.)
    span = max(max_x - min_x, .15 if scale == 100 else 1.)
    ax.set_xlim(min_x - .13 * span, max_x + .13 * span)
    ax.axvline(0, color=style.MUTE, lw=1.)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=scale == 1))
    for i, (a, b, c) in enumerate(zip(low, point, high, strict=True)):
        is_interaction = contrast_at is not None and i >= contrast_at
        hue = style.PURPLE if is_interaction else color
        ax.hlines(i, a, c, color=hue, linewidth=1.65, zorder=2)
        ax.vlines([a, c], i - .075, i + .075, color=hue, linewidth=1., zorder=2)
        ax.scatter(b, i, marker='D' if is_interaction else 'o',
                   s=24, facecolor=hue if a > 0 or c < 0 else 'white', edgecolor=hue,
                   linewidth=.9, zorder=3)
        if exact:
            token = f'{b:+.2f}' if scale == 100 else f'{b:+.0f}'
            token = token.removeprefix('+') if b == 0 else token
            ax.annotate(token, (b, i), xytext=(0, 3.6), textcoords='offset points',
                        ha='center', va='bottom', fontsize=7.7,
                        bbox=dict(facecolor=style.LIGHT if i % 2 == 0 else 'white',
                                  edgecolor='none', pad=.20))


def values(row, metric, *, wide=True):
    prefix = metric + '_' if wide else ''
    return [number(row, prefix + k) for k in ('joint_low', 'delta', 'joint_high')]


def quality_chart(data, synthetic):
    title = '12 个静态端点相对 AP192 的表现'
    fig, axes = canvas(title, '同一 Qwen2.5-VL-7B 宿主读入 192 格    ·    点为测试差值，线为 95% 同时区间',
                       'comparison.csv  /  pairs.csv  /  families.csv',
                       synthetic, len(METRICS), width=15.65, height=15.9, left=.179)
    for ds, row in zip(data, axes, strict=True):
        sort = 'ap' if ds.dataset == 'KSDD2' else 'auroc'
        section(fig, row[0], ds.dataset, f'按{METRICS[sort][0]}点估计排序')
        arms = sorted(ARMS, key=lambda a: (-number(ds.quality[a], sort), a))
        labels = [f'{a}  {ARMS[a]}' for a in arms]
        for metric, ax in zip(METRICS, row, strict=True):
            label, unit, scale, _, denom = METRICS[metric]
            q = ds.quality[AP]
            reference = (f'{count(q, metric):,}/{ds.sizes[denom]:,} 张' if denom else
                         f'{scale * number(q, metric):.2f}%')
            ax.set_title(f'{label}差（{unit}）\nAP192  {reference}', fontsize=10.4, pad=8)
            intervals = [values(ds.pairs[AP, a, AP], metric) for a in arms]
            forest(ax, labels, intervals, metric, show_labels=ax is row[0], exact=True)
    notes(fig,
          '差值按端点减 AP192 计算。正常误报正差表示误报增加。实心点的同时区间不含零，宏排序分数按库内产品等权汇总。',
          '每库每指标分别校正 12 对。整组分层配对重抽 2,000 次并独立重抽校准组、重定阈值。横轴各自标度，精确区间端点见表。')
    return title, fig


def coverage_chart(data, synthetic):
    title = '微小缺陷证据覆盖与同图报警转移'
    fig, axes = canvas(title, '相同微小缺陷图    ·    12 个端点与 AP192',
                       'coverage.csv  /  comparison.csv', synthetic, 3,
                       width=15.65, height=15.9, left=.18, ratios=[1., 1., 1.4])
    prefix_handles = [Line2D([], [], marker=m, color=c, ls='', label=f'前 {k} 格', markersize=5.5)
                      for k, (c, m) in zip(PREFIXES, PREFIX_STYLE, strict=True)]
    cover_handles = [Line2D([], [], marker=m, color=c, ls='', label=label, markersize=5.5)
                     for m, c, label in (('s', style.BLUE, '选全'), ('o', style.TEAL, '命中'))]
    area_handles = [Patch(facecolor=c, label=label) for _, label, c in AREA_STYLE]
    fig.legend(handles=prefix_handles + cover_handles + area_handles, loc='center right',
               bbox_to_anchor=(.975, 1 - 1.01 / fig.get_figheight()),
               ncol=8, frameon=False, fontsize=9, handlelength=1.15, columnspacing=1.1)

    arms = (AP, *ARMS)
    labels = ['AP192  参考', *(f'{a}  {ARMS[a]}' for a in ARMS)]
    for ds, axes_row in zip(data, axes, strict=True):
        area, full, transfer = axes_row
        n = ds.sizes['micro']
        section(fig, area, ds.dataset, f'{n:,} 张微小缺陷图')
        for j, ax in enumerate(axes_row):
            y = rows(ax, labels, show_labels=j == 0, baseline=True)
            ax.set_title(('目标掩码的平均覆盖（%）', '192 格覆盖的图片比例（%）',
                          '最终报警   ← 丢失    /    救回 →  （张）')[j], fontsize=11, pad=10)
        for ax in (area, full):
            ax.set_xlim(-1, 101)
            ax.set_xticks([0, 25, 50, 75, 100])
        by_prefix = [[ds.coverage['micro', a, str(k)] for a in arms] for k in PREFIXES]
        mean_area = np.array([[100 * number(r, 'mean_area') for r in part] for part in by_prefix])
        area.hlines(y, mean_area[0], mean_area[-1], color='#9bacbb', lw=1.2, zorder=2)
        for j, (c, m) in enumerate(PREFIX_STYLE):
            area.scatter(mean_area[j], y + (j - 1) * .12, color=c, marker=m, s=21,
                         edgecolor='white', linewidth=.45, zorder=3)
        last = by_prefix[-1]
        hits = np.array([100 * count(r, 'hit') / n for r in last])
        all_cells = np.array([100 * count(r, 'all_cells') / n for r in last])
        full.hlines(y, all_cells, hits, color='#9bacbb', lw=1.2, zorder=2)
        full.scatter(all_cells, y + .09, color=style.BLUE, marker='s', s=22,
                     edgecolor='white', linewidth=.45, zorder=3)
        full.scatter(hits, y - .09, color=style.TEAL, marker='o', s=22,
                     edgecolor='white', linewidth=.45, zorder=3)
        extent = max(1, max(count(r, side) for r in last for side in ('gain', 'loss')))
        transfer.set_xlim(-1.23 * extent, 1.23 * extent)
        transfer.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        transfer.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{abs(v):g}'))
        transfer.axvline(0, color=style.MUTE, lw=.9)
        for sign, side in ((-1, 'loss'), (1, 'gain')):
            starts = np.zeros(len(arms))
            for level, _, color in AREA_STYLE:
                lengths = sign * np.array([count(r, f'{side}_{level}_at192') for r in last])
                transfer.barh(y, lengths, height=.53, left=starts, color=color, zorder=2)
                starts += lengths
            for i, x in enumerate(starts):
                if x:
                    transfer.annotate(f'{abs(x):.0f}', (x, i), xytext=(sign * 4, 0),
                                      textcoords='offset points', va='center',
                                      ha='right' if sign < 0 else 'left', fontsize=8.8)
    notes(fig,
          '平均覆盖按每图保留的掩码面积比例求均值。命中指至少选到一个相交格，选全指选中全部相交格。32、64 格为选择序列前缀，只有最终 192 格用于回答。',
          '左柱为 AP192 独有报警，右柱为新端点独有报警，无柱表示 0 张。柱内按各图最终掩码保留面积相对 AP192 的变化分色，容差为 10⁻¹⁰。')
    return title, fig


def mechanism_chart(data, synthetic):
    title = '同图机制对照与两项交互'
    fig, axes = canvas(title, '结构对照按左臂减右臂    ·    浅紫行展示四臂差上差',
                       'pairs.csv  /  interactions.csv  /  families.csv',
                       synthetic, len(MECHANISM_METRICS), width=15.65, height=18.2, left=.265)
    labels = [(label, f'{a} − {b}') for (a, b), label in STRUCTURE.items()]
    labels += [(label, f'({a} − {b}) − ({c} − {d})')
               for label, (a, b, c, d) in INTERACTIONS.values()]
    for ds, row in zip(data, axes, strict=True):
        section(fig, row[0], ds.dataset, f'微小 {ds.sizes["micro"]:,} 张    ·    正常 {ds.sizes["normal"]:,} 张')
        for metric, ax in zip(MECHANISM_METRICS, row, strict=True):
            label, unit, _, _, _ = METRICS[metric]
            ax.set_title(f'{label}差（{unit}）', fontsize=11, pad=10)
            intervals = [values(p, metric) for p in ds.structure]
            intervals += [values(ds.interactions[tag, metric], metric, wide=False)
                          for tag in INTERACTIONS]
            forest(ax, labels, intervals, metric, show_labels=False, contrast_at=len(STRUCTURE))
        ax = row[0]
        for i, (label, formula) in enumerate(labels):
            ax.annotate(label, (0, i - .17), xycoords=ax.get_yaxis_transform(),
                        xytext=(-8, 0), textcoords='offset points', ha='right', va='center',
                        fontsize=8.9, color=style.INK)
            ax.annotate(formula, (0, i + .21), xycoords=ax.get_yaxis_transform(),
                        xytext=(-8, 0), textcoords='offset points', ha='right', va='center',
                        fontsize=8., color=style.MUTE)
    notes(fig,
          '线为 95% 同时区间，实心点表示区间不含零。每库每指标分别校正 12 项结构对照和 2 项差上差。整组分层配对重抽 2,000 次，独立重抽校准组并重定阈值。',
          '联合开启同时置 β=0.1 并切换至残差相关覆盖秩。混合选点结合残差多样性与同格分重排。宏排序按产品等权，各面板横轴单独标度。')
    return title, fig


def run(*, preview=False, verify=False, fixture=None):
    require(fixture is None or preview, 'synthetic fixtures require --preview')
    source = OUT if fixture is None else fixture
    target = (PREVIEW / 'synthetic' if fixture is not None else PREVIEW) if preview else OUT / 'figures'
    if verify:
        require(target.is_dir(), f'missing SVG directory: {target}')
    data = read_evaluations(source)
    style.configure()
    original = style.FIGS
    style.FIGS = target
    try:
        for name, draw in (('ap192_differences', quality_chart), ('coverage_transfers', coverage_chart),
                           ('mechanism_contrasts', mechanism_chart)):
            title, fig = draw(data, fixture is not None)
            print(name, style.display(fig, name, 'E006 P5 · ' + title, verify,
                                      target if preview and not verify else None), flush=True)
    finally:
        style.FIGS = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', action='store_true', help='write SVG and PNG in experiment scratch')
    parser.add_argument('--verify', action='store_true', help='verify the existing SVGs byte for byte')
    parser.add_argument('--fixture', type=Path, help='read synthetic publication CSVs in preview mode')
    args = parser.parse_args()
    if args.fixture is not None and not args.preview:
        parser.error('--fixture requires --preview')
    run(preview=args.preview, verify=args.verify, fixture=args.fixture)


if __name__ == '__main__':
    main()

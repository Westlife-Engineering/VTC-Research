"""Deterministic Chinese figures from the signed P4 publication tables."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import os
from pathlib import Path

# Keep matplotlib's generated font cache beside the preview output.
os.environ['MPLCONFIGDIR'] = str(Path(os.environ['R']) / 'tmp/conditional/mpl')

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch

import plots6 as st
from plots6 import Line2D, R, np, plt, require, ticker

import grid as g

OUT = Path(__file__).resolve().parent / 'results'
DS = ('VisA', 'MVTec', 'KSDD2')
PRODUCTS = (12, 15, 1)
METRICS = ('micro_tp', 'fp', 'tp', 'auroc', 'ap', 'micro_at_05')
LABEL = dict(zip(METRICS, ('微小检出', '正常误报', '总检出', '宏 AUROC', '宏 AP', '微小检出率＠5% FPR')))
CORE = ('micro_tp', 'fp', 'auroc', 'ap')
ORDER_COUNTS = (738, 2232, 3024, 1728, 288)
EXTERNAL = dict(AP_to_host='AP192 → 路径', host_to_AP='路径 → AP192',
                low_to_host='正常最低 → 路径', host_to_high='路径 → 正常最高',
                anchor='参考端点互换')
PARTS = dict(D='D', A='A', **{'lambda': 'λ', 'beta': 'β', 'C': 'C', 'activation': '启停'})
LEVELS = dict(D={'base': '原始', 'res': '残差'}, A={'base': '原始', 'mid': '16 层', 'ap': 'AP'},
              **{'lambda': dict(zip(('2', '4', '8'), ('2', '4', '8'))),
                 'beta': {'fixed': '固定', 'linear': '线性'},
                 'C': {'base': '原始', 'rank': '秩'},
                 'activation': {'off': '关闭', 'fixed/base': '固定·原始', 'fixed/rank': '固定·秩',
                                'linear/base': '线性·原始', 'linear/rank': '线性·秩'}})
FIVE = 'D+A+lambda+beta+C'
RECORDS = {a: g.PROBES[a] for a in g.PATHS}
SINGLES = tuple(a for a, r in RECORDS.items() if r['n_changed'] == 1)
MULTI = tuple(a for a, r in RECORDS.items() if (r['n_changed'] or 0) >= 2)
TRACED = tuple(a for a in g.ARMS if a not in ('D', 'PatchCore224', 'AnomalyDINO672'))
TRANSFER_KEYS = {(a, ref) for a in TRACED for ref in ((g.AP, 'low', 'high') if a in RECORDS else (g.AP,))}
TRANSFER_FIELDS = ('gain', 'loss', 'gain_more', 'gain_same', 'gain_less',
                   'loss_more', 'loss_same', 'loss_less', 'gain_reference_full_missed',
                   'loss_retained_but_missed')
COVER_COLORS = (st.TEAL, '#8ca5b7', st.ORANGE)
DIFF = LinearSegmentedColormap.from_list(
    'conditional_difference', ('#ab492a', '#f8e4d8', '#f9fafb', '#c6e8e0', '#126563'))


def checked(path, columns, keys, expected, dataset=None):
    fields = (*keys, *columns, *(('dataset',) if dataset else ()))
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        require(len(header) == len(set(header)) and set(fields) <= set(header), f'{path}: columns')
        rows = {}
        for row in reader:
            require(None not in row and all(x is not None for x in row.values()), f'{path}: row width')
            require(dataset is None or row['dataset'] == dataset, f'{path}: wrong dataset')
            key = row[keys[0]] if len(keys) == 1 else tuple(row[k] for k in keys)
            require(key not in rows, f'{path}: duplicate key {key}')
            rows[key] = row
    need = expected if isinstance(expected, int) else len(expected)
    require(len(rows) == need and (isinstance(expected, int) or rows.keys() == set(expected)),
            f'{path}: expected {need:,} unique rows and matching keys, got {len(rows):,}')
    return rows


def scale(metric):
    return 100 if metric in ('auroc', 'ap', 'micro_at_05') else 1


def unit(metric):
    return '百分点' if scale(metric) == 100 else '张'


def axis_label(metric, orient=False):
    name = '减少的误报' if orient and metric == 'fp' else LABEL[metric]
    return f'{name}（{unit(metric)}）'


def number(rows, name):
    values = np.array([float(r[name]) for r in rows])
    require(np.isfinite(values).all(), f'{name}: nonfinite')
    return values


def inventory():
    row = checked(OUT / 'inventory.csv',
                  ('family', 'group', 'low', 'high', 'changes', 'n_changed', *g.FACTORS),
                  ('arm',), g.ARMS)
    for a in g.GRID:
        require(row[a]['group'] == 'grid' and all(
            row[a][k] == ('' if v is None else str(v)) for k, v in g.relabel(g.COORD[a]).items()),
            f'inventory: grid coordinates {a}')
    for a, r in RECORDS.items():
        keys = ('low', 'high', 'group', 'changes', 'n_changed')
        require(all(row[a][k] == ('' if r[k] is None else str(r[k])) for k in keys),
                f'inventory: ordered pair {a}')
    require(tuple(Counter(RECORDS[a]['n_changed'] for a in g.CROSS)[j] for j in range(1, 6))
            == ORDER_COUNTS, 'inventory: factorial order sizes')
    require(Counter(RECORDS[a]['group'] for a in g.MARGIN) ==
            dict(AP_to_host=212, host_to_AP=212, low_to_host=213, host_to_high=213, anchor=4),
            'inventory: external groups')


def read_dataset(dataset):
    def read(name, fields, expect, keys=('arm',)):
        return checked(OUT / dataset / (name + '.csv'), fields, keys, expect, dataset)

    cohort = read('cohort', ('normal', 'positive', 'micro', 'products'), (dataset,), ('dataset',))[dataset]
    require(int(cohort['products']) == PRODUCTS[DS.index(dataset)], f'{dataset}: product count')
    signed = ('AP192_strict', 'static_strict', 'both_endpoints_strict')
    d = {}
    d['cohort'] = cohort
    d['quality'] = read('comparison',
                        (*METRICS, 'strongest_static', *signed,
                         *(f'{ref}_{m}_delta' for ref, m in product(('AP192', 'static'), METRICS))),
                        g.ARMS)
    d['endpoints'] = read('endpoint_comparison',
                          ('low', 'high', 'both_endpoints_strict',
                           *(f'{s}_{m}_delta' for s, m in product(('low', 'high', 'best_endpoint'), METRICS))),
                          g.PATHS)
    d['singles'] = read('single_switches', ('factor', 'from_level', 'to_level', 'low', 'high'), SINGLES)
    d['nonadd'] = read('nonadditivity',
                       ('low', 'high', 'changes', 'single_count',
                        *(f'{m}_{k}' for m, k in product(METRICS[:-1], ('point', 'joint_sign')))),
                       MULTI)
    d['external'] = read('external_switches', ('group', 'low', 'high'), g.MARGIN)
    d['partition'] = read('partition', ('same_delta', 'cross_delta', 'mass_low', 'mass_high', 'mass_cross'),
                          g.ARMS)
    d['prefix'] = read('retention_prefix',
                       ('micro', 'retained_but_missed',
                        *(f'{k}_{n}' for k, n in product(('hit', 'all_cells', 'mean_area'), (32, 64, 192)))),
                       TRACED)
    d['transfers'] = read('retention_transfers', ('reference', 'micro', *TRANSFER_FIELDS),
                          TRANSFER_KEYS, ('arm', 'comparator'))
    d['bands'] = read('family_bands', ('n', 'radius', 'valid', 'positive_bound', 'negative_bound'),
                      tuple(product((*g.TARGETS, 'low', 'high'), METRICS))
                      + tuple(product(('additive_high',), METRICS[:-1])), ('reference', 'metric'))
    d['risk'] = read('risk_by_product', tuple(f'{k}_{s}' for k, s in
                                             product(('normal', 'micro', 'positive'), ('low', 'high'))),
                     int(cohort['products']), ('category',))
    d['robust'] = read('robustness', ('micro_lower', 'micro_upper', 'fp_lower', 'fp_upper',
                                     'same_epsilon_strict', 'omitted_strict'), g.ARMS)
    q = d['quality']
    for a, r in d['endpoints'].items():
        require(all(r[k] == RECORDS[a][k] for k in ('low', 'high'))
                and r['both_endpoints_strict'] == q[a]['both_endpoints_strict'], f'{dataset}: endpoints {a}')
    for a, r in d['nonadd'].items():
        require(int(r['single_count']) == RECORDS[a]['n_changed'] and
                all(r[k] == RECORDS[a][k] for k in ('low', 'high', 'changes')),
                f'{dataset}: factor order {a}')
    for a, r in d['singles'].items():
        require(r['factor'] == RECORDS[a]['changes']
                and all(r[k] == RECORDS[a][k] for k in ('low', 'high')), f'{dataset}: single {a}')
    for a, r in d['external'].items():
        require(all(r[k] == RECORDS[a][k] for k in ('low', 'high', 'group')), f'{dataset}: external {a}')
    for key, row in d['bands'].items():
        require(int(row['valid']) == 2000 and 0 <= float(row['radius']) < float('inf') and
                int(row['n']) == (len(MULTI) if key[0] == 'additive_high' else len(g.PATHS)),
                f'{dataset}: invalid simultaneous band {key}')
    for m in METRICS[:-1]:
        marks = Counter(r[m + '_joint_sign'] for r in d['nonadd'].values())
        band = d['bands']['additive_high', m]
        require(marks['1'] == int(band['positive_bound']) and marks['-1'] == int(band['negative_bound'])
                and marks.keys() <= {'-1', '0', '1'}, f'{dataset}: simultaneous signs {m}')
    for k in ('normal', 'micro', 'positive'):
        require(sum(int(r[f'{k}_{s}']) for r in d['risk'].values() for s in ('low', 'high'))
                == int(cohort[k]), f'{dataset}: risk denominator {k}')
    for (a, side), row in d['transfers'].items():
        ref = g.AP if side == g.AP else RECORDS[a][side]
        require(row['reference'] == ref and row['micro'] == cohort['micro']
                and int(row['gain']) - int(row['loss']) == int(q[a]['micro_tp']) - int(q[ref]['micro_tp'])
                and all(int(row[k]) == sum(int(row[k + '_' + w]) for w in ('more', 'same', 'less'))
                        for k in ('gain', 'loss')), f'{dataset}: coverage accounting {a}/{side}')
    return d


def headline(fig, title, dataset=None, caption=''):
    scope = '   /   '.join(x for x in ('E006', 'P4', dataset, caption, 'H = 1[z ≥ 2]') if x)
    st.heading(fig, title, scope)


def notes(fig, *lines):
    h = fig.get_figheight()
    for i, line in enumerate(reversed(lines)):
        fig.text(.033, (.22 + i * .24) / h, line, color=st.MUTE, fontsize=9.15)


def delta_matrix(data, dataset):
    """All 90 × 90 pairs, with the diagonal showing the fixed endpoint."""
    fig, axes = plt.subplots(3, 2, figsize=(13.6, 16.4))
    fig.subplots_adjust(left=.10, right=.91, top=.913, bottom=.103, wspace=.33, hspace=.39)
    headline(fig, '低风险与高风险端点的完整配对轮廓', dataset, '8,010 个有向切换及 90 个静态端点')
    qualities = [data['quality'][a] for a in g.ARMS]
    block_levels = ('原 D · 原 A', '原 D · 16 层 A', '原 D · AP A',
                    '残差 D · 原 A', '残差 D · 16 层 A', '残差 D · AP A')
    for ax, m in zip(axes.flat, (*CORE, 'tp', 'micro_at_05'), strict=True):
        direction = -1 if m == 'fp' else 1
        z = number(qualities, f'AP192_{m}_delta')[g.TABLE] * scale(m) * direction
        extent = max(float(np.max(abs(z))), 1.e-8)
        im = ax.imshow(z, cmap=DIFF, norm=TwoSlopeNorm(vmin=-extent, vcenter=0., vmax=extent),
                       interpolation='nearest', aspect='equal')
        bar = fig.colorbar(im, ax=ax, pad=.02, shrink=.86)
        bar.locator = ticker.MaxNLocator(nbins=5, integer=scale(m) == 1)
        bar.update_ticks()
        bar.ax.tick_params(labelsize=8)
        for x in range(5, 90, 5):
            lw = .72 if x % 15 == 0 else .28
            ax.axvline(x - .5, color='white', lw=lw, alpha=.83)
            ax.axhline(x - .5, color='white', lw=lw, alpha=.83)
        ax.plot([-.5, 89.5], [-.5, 89.5], lw=.88, ls=(0, (2, 2)), color=st.INK)
        ticks = [7 + 15 * j for j in range(6)]
        ax.set_xticks(ticks, block_levels, rotation=32, ha='right')
        ax.set_yticks(ticks, block_levels)
        ax.tick_params(labelsize=8.3, pad=3)
        ax.set_xlabel('高风险端点', labelpad=6)
        ax.set_ylabel('低风险端点', labelpad=8)
        ax.set_title(axis_label(m, orient=True) + '   /   相对 AP192', fontsize=11, loc='left', pad=10)
    notes(fig, '每个 D × A 大块中的 λ = 2、4、8。每档内依次为关闭、固定·原始 C、线性·原始 C、固定·秩 C、线性·秩 C。',
          'D 的残差使用 10 个近邻。固定 β = 0.1，线性 β 终值为 0.2。虚线为同一端点的静态结果，绿色表示改善，同一面板用对称色标。')
    return fig


def groups(data, single):
    found = defaultdict(list)
    if single:
        for a in SINGLES:
            r = data['singles'][a]
            found[r['factor'], r['from_level'], r['to_level']].append(a)
        return [(f'{PARTS[k]}  {LEVELS[k][a]} → {LEVELS[k][b]}', paths, k)
                for k in PARTS for (factor, a, b), paths in sorted(found.items()) if factor == k]
    for a in MULTI:
        found[RECORDS[a]['n_changed'], RECORDS[a]['changes']].append(a)
    return [(' + '.join(PARTS[k] for k in name.split('+')), paths, n)
            for (n, name), paths in sorted(found.items())]


def distribution(data, dataset, single):
    """Draw directional point-effect profiles and all nonadditivity combinations."""
    grouped = groups(data, single)
    require(len(grouped) == (26 if single else 33), f'{dataset}: factor families')
    height = 3.06 + .305 * len(grouped)
    mets = METRICS if single else METRICS[:-1]
    fig, axes = plt.subplots(1, len(mets), figsize=(16.4, height))
    fig.subplots_adjust(left=.167, right=.978, top=1 - 1.30 / height,
                        bottom=.86 / height, wspace=.235)
    title = '逐项切换的方向与背景敏感性' if single else '多项切换偏离单项效应相加的程度'
    headline(fig, title, dataset, ('738 条单项切换' if single else '7,272 条多项切换'))
    fig.legend(handles=[Line2D([], [], lw=.9, color=st.MUTE, label='最小至最大'),
                        Line2D([], [], lw=4.5, color=st.BLUE, label='中间 50%'),
                        Line2D([], [], ls='', marker='o', color=st.INK, label='中位数')],
               ncol=3, frameon=False, loc='center right', bbox_to_anchor=(.981, 1 - .63 / height))
    labels = [f'{name}    {len(paths):,}' for name, paths, _ in grouped]
    y = np.arange(len(grouped))
    for j, (m, ax) in enumerate(zip(mets, axes, strict=True)):
        source = data['endpoints' if single else 'nonadd']
        field = 'low_' + m + '_delta' if single else m + '_point'
        quantiles = np.array([np.quantile(number([source[a] for a in paths], field) * scale(m),
                                          [0., .25, .5, .75, 1.])
                              for _, paths, _ in grouped])
        for i, group in enumerate(grouped):
            section = group[2]
            if i % 2 == 0:
                ax.axhspan(i - .49, i + .49, color=st.LIGHT, lw=0)
            if not single and section == 5:
                ax.axhspan(i - .49, i + .49, color=st.SEA, lw=0)
            if i and grouped[i - 1][2] != section:
                ax.axhline(i - .5, color='#b8c6cf', lw=.9)
        q0, q1, mid, q3, q4 = quantiles.T
        ax.hlines(y, q0, q4, color=st.MUTE, lw=.75)
        ax.hlines(y, q1, q3, color=st.BLUE, lw=4)
        ax.scatter(mid, y, s=16, color=st.INK, edgecolor='white', lw=.45, zorder=4)
        ax.axvline(0, lw=.8, color=st.MUTE)
        ax.set_ylim(len(y) - .45, -.55)
        ax.set_yticks(y, labels if j == 0 else [])
        ax.tick_params(labelsize=8.7)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4, integer=scale(m) == 1))
        ax.grid(axis='x')
        ax.set_title(axis_label(m), fontsize=10.1, loc='left', pad=10)
    if single:
        notes(fig, '箭头从低风险端点指向高风险端点，方向标签末尾为组合数。点差为切换策略减固定低端点，误报差为负表示误报减少。',
              '启停把 β 与 C 一起计为一项；β 与 C 单变行的两端均已开启抑制。区间展示不同参数背景的点差分布。')
    else:
        notes(fig, '同一行汇总所有改变该组部件的有向对。误报的正非加性表示超过单项效应之和的额外误报。绿色底行含全部五个部件。',
              '区间展示点估计的分布。每条切换臂按其正常校准分数重定报警阈值，非加性同时包含阈值校准和指标的非线性。')
    return fig


def five_way(datasets):
    mets = METRICS[:-1]
    names = tuple(datasets)
    height = 2.39 + 2.6 * len(names)
    fig, axes = plt.subplots(len(names), len(mets), figsize=(15.5, height), squeeze=False)
    fig.subplots_adjust(left=.084, right=.975, top=1 - 1.55 / height, bottom=1.07 / height,
                        wspace=.235, hspace=.46)
    headline(fig, '五项同时切换，与同一低端点的五个单项效应相比较',
             ' / '.join(names), '每库 288 个有向对，D、A、λ、β、C 同时变化')
    colors = {'-1': st.ORANGE, '0': '#8ca5b7', '1': st.TEAL}
    fig.legend(handles=[Line2D([], [], lw=.9, color=st.MUTE, ls='--', label='单项可相加')]
                       + [Line2D([], [], ls='', color=colors[key], marker='o',
                                 label=label) for key, label in
                          (('1', '同时区间全为正'), ('-1', '同时区间全为负'), ('0', '区间含零'))],
               ncol=4, loc='center', frameon=False, bbox_to_anchor=(.57, 1 - 1.03 / height))
    for i, (ds, data) in enumerate(datasets.items()):
        arms = [a for a in MULTI if RECORDS[a]['changes'] == FIVE]
        require(len(arms) == 288, f'{ds}: five-way inventory')
        for j, (m, ax) in enumerate(zip(mets, axes[i], strict=True)):
            y = number([data['endpoints'][a] for a in arms], f'low_{m}_delta') * scale(m)
            rows = [data['nonadd'][a] for a in arms]
            x = y - number(rows, m + '_point') * scale(m)
            interval = max(float(np.max(abs(np.r_[x, y]))), .1)
            ax.set(xlim=(-1.08 * interval, 1.08 * interval), ylim=(-1.08 * interval, 1.08 * interval))
            ax.axvline(0, color=st.GRIDLINE, lw=.8)
            ax.axhline(0, color=st.GRIDLINE, lw=.8)
            ax.plot([-interval, interval], [-interval, interval], color=st.MUTE, ls='--', lw=.8)
            flags = np.array([r[m + '_joint_sign'] for r in rows])
            for k in ('0', '-1', '1'):
                mask = flags == k
                ax.scatter(x[mask], y[mask], s=11 if k == '0' else 17, color=colors[k],
                           alpha=.55 if k == '0' else .88, edgecolors='none', zorder=2 if k == '0' else 3)
            ax.text(.04, .945, f'正 {(flags == "1").sum()}  /  负 {(flags == "-1").sum()}',
                    transform=ax.transAxes, ha='left', va='top', fontsize=8.3, color=st.MUTE)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4, integer=scale(m) == 1))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, integer=scale(m) == 1))
            ax.tick_params(labelsize=8.3)
            if i == 0:
                ax.set_title(axis_label(m), fontsize=10.4, pad=10)
            if j == 0:
                ax.set_ylabel(ds + '\n实际改变', labelpad=8, fontsize=9.2)
            if i == len(names) - 1:
                ax.set_xlabel('单项效应之和', labelpad=5)
    notes(fig, '实际改变为切换策略减固定低风险端点。点到对角线的纵向差是非加性，误报面板上方代表额外误报。',
          '每库每指标的同时区间在 7,272 条多项切换上校正。与低端点的正差或正非加性不等于超过两个固定端点。')
    return fig


def path_groups():
    return ([(f'{n} 项切换', [a for a in g.CROSS if RECORDS[a]['n_changed'] == n])
             for n in range(1, 6)]
            + [(label, [a for a in g.MARGIN if RECORDS[a]['group'] == name])
               for name, label in EXTERNAL.items()])


def path_overview(datasets):
    names = tuple(datasets)
    paths = path_groups()
    y = np.arange(len(paths))
    height = 2.63 + 3.95 * len(names)
    fig, axes = plt.subplots(len(names), 3, figsize=(14.2, height), squeeze=False)
    fig.subplots_adjust(left=.172, right=.968, top=1 - 1.37 / height, bottom=1.31 / height,
                        hspace=.33, wspace=.27)
    headline(fig, '切换方向决定报警筛选与排序的变化', ' / '.join(names), '全量 8,864 条有向切换')
    for i, (ds, data) in enumerate(datasets.items()):
        quality = data['quality']
        primary = quality[g.AP]['strongest_static']
        ax, rank, ap = axes[i]
        for j, a in enumerate(axes[i]):
            for k in (0, 2, 4, 6, 8):
                a.axhspan(k - .49, k + .49, lw=0, color=st.LIGHT)
            a.axhline(4.5, color='#b8c6cf', lw=.8)
            a.set_ylim(len(y) - .5, -.5)
            a.set_yticks(y, [f'{label}   {len(arms):,}' for label, arms in paths] if not j else [])
            a.grid(axis='x')
            a.tick_params(labelsize=8.8)
        ax.set_title(f'{ds}    通过筛选的策略比例（%）', loc='left', fontsize=10.5, pad=12)
        rank.set_title('宏 AUROC 变化分解（百分点）', loc='left', fontsize=10.5, pad=12)
        ap.set_title('宏 AP 变化分布（百分点）', loc='left', fontsize=10.5, pad=12)
        for j, (key, color, mark, text) in enumerate((
                ('AP192_strict', st.INDIGO, 'o', 'AP192'),
                ('static_strict', st.ORANGE, 's', f'静态参照  {primary}'),
                ('both_endpoints_strict', st.TEAL, 'D', '两个固定端点'))):
            values = [100 * sum(int(quality[a][key]) for a in arms) / len(arms) for _, arms in paths]
            ax.scatter(values, y + (j - 1) * .21, zorder=3, color=color, s=20, marker=mark, label=text)
        ax.set_xlim(-3, 103)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        for j, (key, color, marker, label) in enumerate((
                ('same_delta', st.BLUE, 'o', '同侧'),
                ('cross_delta', st.GOLD, 's', '跨风险'))):
            values = [100 * number([data['partition'][a] for a in arms], key).mean() for _, arms in paths]
            rank.scatter(values, y + (j - .5) * .25, color=color, s=20, marker=marker, label=label, zorder=3)
            rank.hlines(y + (j - .5) * .25, 0, values, color=color, lw=.9)
        for j, (ref, color, mark, label) in enumerate((
                ('AP192', st.INDIGO, 'o', '相对 AP192'),
                ('static', st.ORANGE, 's', '相对静态参照'))):
            bars = np.asarray([np.quantile(100 * number([quality[a] for a in arms], ref + '_ap_delta'),
                                           [0., .25, .5, .75, 1.]) for _, arms in paths])
            z = y + (j - .5) * .29
            ap.hlines(z, bars[:, 0], bars[:, 4], color=color, lw=.7, alpha=.85)
            ap.hlines(z, bars[:, 1], bars[:, 3], color=color, lw=3.1, alpha=.75)
            ap.scatter(bars[:, 2], z, marker=mark, color=color, s=19, edgecolor='white',
                       lw=.4, label=label, zorder=3)
        for a in (rank, ap):
            a.axvline(0, color=st.MUTE, lw=.75)
            a.xaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
        for a in axes[i]:
            a.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.095),
                     fontsize=7.5, ncol=len(a.get_legend_handles_labels()[0]), handletextpad=.28,
                     columnspacing=.8, borderaxespad=0.)
    notes(fig, '筛选要求微小检出更多、误报不增且宏 AUROC 不降。静态参照按各库规则在同预算固定端点中事后选出。AP 横线显示全距，粗段为中间 50%。',
          '排序分解以 AP192 为参照，点是组内均值。同侧为都低与都高的正负图对，跨风险含分支分数偏移。各图对用该产品全部正负对作分母。')
    return fig


def transfer_bars(ax, values, y):
    for direction, side in ((-1, 'loss'), (1, 'gain')):
        left = np.zeros(len(y))
        for j, level in enumerate(('more', 'same', 'less')):
            x = direction * values[side + '_' + level]
            ax.barh(y, x, left=left, height=.56, color=COVER_COLORS[j], linewidth=0)
            left += x
    ax.axvline(0, color=st.MUTE, lw=.8)
    ax.grid(axis='x')
    ax.set_ylim(len(y) - .5, -.5)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    ax.tick_params(labelsize=8.6)


def coverage_directions(datasets):
    names = tuple(datasets)
    paths = path_groups()
    y = np.arange(len(paths))
    refs = (g.AP, 'low', 'high')
    height = 2.53 + 3.27 * len(names)
    fig, axes = plt.subplots(len(names), 3, figsize=(14.8, height), squeeze=False)
    fig.subplots_adjust(left=.164, right=.964, top=1 - 1.52 / height, bottom=1.26 / height,
                        hspace=.36, wspace=.165)
    headline(fig, '微小缺陷救回与漏报时，目标面积向哪个方向变化',
             ' / '.join(names), '按实际报警转移汇总 8,864 条切换')
    fig.legend(handles=[Patch(color=c, label='保留面积' + k)
                        for c, k in zip(COVER_COLORS, ('增加', '相同', '减少'), strict=True)],
               loc='center right', bbox_to_anchor=(.963, 1 - 1.00 / height), frameon=False, ncol=3)
    for i, (ds, data) in enumerate(datasets.items()):
        micro = int(data['cohort']['micro'])
        columns = []
        for ref in refs:
            columns.append({f'{side}_{level}': np.array(
                [100. * sum(int(data['transfers'][a, ref][f'{side}_{level}']) for a in arms)
                 / (len(arms) * micro) if micro else 0. for _, arms in paths])
                            for side, level in product(('gain', 'loss'), ('more', 'same', 'less'))})
        extent = max(float(max(sum(col[k] for k in col if k.startswith(side)).max()
                               for col in columns for side in ('gain', 'loss'))), 1.)
        for j, (values, ax) in enumerate(zip(columns, axes[i], strict=True)):
            for k in (0, 2, 4, 6, 8):
                ax.axhspan(k - .49, k + .49, color=st.LIGHT, lw=0, zorder=0)
            ax.axhline(4.5, color='#b8c6cf', lw=.8)
            transfer_bars(ax, values, y)
            ax.set_xlim(-1.06 * extent, 1.06 * extent)
            ax.set_title((f'{ds}   /   ' if not j else '') +
                         ('相对 AP192', '相对固定低端点', '相对固定高端点')[j], pad=9,
                         fontsize=10.5, loc='left')
            ax.set_yticks(y, [label for label, _ in paths] if not j else [])
            if i == len(names) - 1:
                ax.set_xlabel('← 丢失报警       配对比例（%）       救回报警 →', fontsize=8.9)
    notes(fig, '面积按最终 192 格覆盖的目标像素比例计算。每个柱的分母是该组策略数 × 本库微小异常图数，同一张图可出现在多条切换中。',
          '较多的目标面积和更好的实际报警可以分离。报警分别使用各策略自己的正常校准阈值。同行三面板共用尺度。')
    return fig


def example_pairs(data, dataset):
    key = 'ap' if dataset == 'KSDD2' else 'micro_tp'
    q = data['quality']
    all_five = [a for a in MULTI if RECORDS[a]['changes'] == FIVE]

    def reversed_pair(arm):
        r = RECORDS[arm]
        return g.NAMES[r['high'], r['low']]

    def point(a):
        return float(data['nonadd'][a][key + '_point'])

    def effect(a):
        return float(q[a]['AP192_' + key + '_delta'])

    up = max(all_five, key=point)
    down = min((a for a in all_five if a not in (up, reversed_pair(up))), key=point)
    external = max((a for a in g.MARGIN if RECORDS[a]['group'] == 'AP_to_host'), key=effect)
    return [('五项非加性最高', up), ('同端点反向', reversed_pair(up)),
            ('其余五项非加性最低', down), ('同端点反向', reversed_pair(down)),
            ('AP192 低端峰值', external), ('同端点反向', reversed_pair(external)),
            ('P3 见证', g.P3)]


def format_path(a):
    if a not in RECORDS:
        return a
    r = RECORDS[a]
    return f'{a}    {r["low"]} → {r["high"]}'


def case_details(data, dataset):
    cases = example_pairs(data, dataset)
    arms = [a for _, a in cases]
    y = np.arange(len(arms))
    q, prefix = data['quality'], data['prefix']
    fig, axes = plt.subplots(1, 6, figsize=(16.8, 6.26),
                             gridspec_kw={'width_ratios': [1., .86, .91, 1.18, 1.31, .92]})
    fig.subplots_adjust(left=.234, right=.981, top=.739, bottom=.173, wspace=.19)
    count = sum(int(row['micro_high']) for row in data['risk'].values())
    headline(fig, '互换风险两端后，比较选点与实际报警', dataset,
             f'相对 AP192 的同图比较   /   高风险微小图 {count} / {data["cohort"]["micro"]}')
    focus = 'ap' if dataset == 'KSDD2' else 'micro_tp'
    fig.legend(handles=[Line2D([], [], ls='', color=c, marker=marker, label=f'前 {n} 格')
                        for n, c, marker in zip((32, 64, 192), (st.GOLD, st.BLUE, st.TEAL), ('^', 's', 'o'))]
                       + [Patch(color=c, label='面积' + k)
                          for c, k in zip(COVER_COLORS, ('增加', '相同', '减少'), strict=True)],
               frameon=False, loc='center right', bbox_to_anchor=(.976, .823), ncol=6, fontsize=8.6)
    for j, ax in enumerate(axes):
        for i in (0, 4, 6):
            ax.axhspan(i - .49, min(len(y) - .51, i + (1.49 if i < 6 else .49)), color=st.LIGHT, lw=0, zorder=0)
        for i in (1.5, 3.5, 5.5):
            ax.axhline(i, color=st.GRIDLINE, lw=.9)
        ax.set_ylim(len(y) - .5, -.5)
        ax.set_yticks(y, [label + '   ' + format_path(a) for label, a in cases] if not j else [])
        ax.tick_params(axis='both', labelsize=8.4)
        ax.grid(axis='x')
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    for ax, m, color in zip(axes[:3], ('micro_tp', 'fp', 'ap'), (st.BLUE, st.ORANGE, st.INDIGO), strict=True):
        point = number([q[a] for a in arms], f'AP192_{m}_delta') * scale(m)
        ax.axvline(0, color=st.MUTE, lw=.75)
        if m in ('micro_tp', 'fp'):
            stem = 'micro' if m == 'micro_tp' else 'fp'
            base = float(q[g.AP][m])
            robust = [data['robust'][a] for a in arms]
            lo = number(robust, stem + '_upper') - base
            hi = number(robust, stem + '_lower') - base
            ax.hlines(y, lo, hi, color=color, lw=1.15, alpha=.85)
            ax.plot(lo, y, marker='|', ls='', color=color, ms=6, alpha=.85)
            ax.plot(hi, y, marker='|', ls='', color=color, ms=6, alpha=.85)
        ax.scatter(point, y, s=23, color=color, edgecolor='white', lw=.45, zorder=3)
        ax.set_title(axis_label(m), fontsize=9.4, pad=7)
        ax.margins(x=.15)
    area = axes[3]
    area.axvline(0, color=st.MUTE, lw=.75)
    for k, (n, color, marker) in enumerate(zip((32, 64, 192), (st.GOLD, st.BLUE, st.TEAL),
                                              ('^', 's', 'o'), strict=True)):
        key = f'mean_area_{n}'
        if int(data['cohort']['micro']):
            delta = 100 * (number([prefix[a] for a in arms], key) - float(prefix[g.AP][key]))
            area.scatter(delta, y + .16 * (k - 1), s=22, marker=marker, color=color, zorder=3)
    if not int(data['cohort']['micro']):
        area.text(.5, .5, '无微小异常图', transform=area.transAxes, ha='center')
    area.set_title('目标面积差（百分点）', fontsize=9.4, pad=7)
    area.margins(x=.18)
    band = [data['transfers'][a, g.AP] for a in arms]
    pairs = {k: number(band, k) for k in TRANSFER_FIELDS}
    transfer_bars(axes[4], pairs, y)
    axes[4].set_title('丢失 ← 报警 → 救回（张）', fontsize=9.4, pad=7)
    axes[4].margins(x=.14)
    axes[5].set_title('选全仍漏报（张）', fontsize=9.4, pad=7)
    axes[5].set_xticks([])
    for iy, r in enumerate(band):
        axes[5].text(.5, iy, f'{r["gain_reference_full_missed"]}  /  {r["loss_retained_but_missed"]}',
                     ha='center', va='center', color=st.INK, fontsize=9.4)
    cutoff_label = LABEL[focus]
    notes(fig, f'五项样例按{cutoff_label}非加性选最高及其余最低的有向对，并列时按冻结清单；AP192 低端峰值按{cutoff_label}选取。紧邻行交换原低、高端点。',
          '检出和误报短线为策略自身报警阈值扰动 ±10⁻⁶ 后的数值范围。最右列依次为参照本已选全但漏报且被救回的张数、候选仍选全但丢失报警的张数。')
    return fig


def run(verify=False, preview=False, partial=False):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only. Source runtime.sh first.')
    require(preview or not partial, 'partial data is only supported in preview mode')
    inventory()
    names = DS[:2] if partial else DS
    datasets = {ds: read_dataset(ds) for ds in names}
    for ds, data in datasets.items():
        print(ds, f'{len(data["quality"]):,} 策略，{len(data["singles"]):,} 单变，'
              f'{len(data["nonadd"]):,} 多变，{len(data["transfers"]):,} 覆盖转移', flush=True)
    st.configure()
    preview_dir = R / 'tmp/conditional' / ('partial' if partial else 'preview') if preview else None
    # Verify published SVG bytes in either mode without rewriting preview PNGs.
    st.FIGS = preview_dir if verify and preview else OUT / 'figures'

    def display(fig, name):
        path = None if verify else preview_dir
        print(name, st.display(fig, name, 'E006 P4 ' + name, verify, path), flush=True)

    for ds, data in datasets.items():
        suffix = '_' + ds.lower()
        display(delta_matrix(data, ds), 'pair_grid' + suffix)
        display(distribution(data, ds, single=True), 'single_switches' + suffix)
        display(distribution(data, ds, single=False), 'nonadditivity' + suffix)
        display(case_details(data, ds), 'direction_examples' + suffix)
    display(five_way(datasets), 'five_way')
    display(path_overview(datasets), 'path_overview')
    display(coverage_directions(datasets), 'coverage_directions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='compare existing SVG bytes')
    parser.add_argument('--preview', action='store_true', help='write SVG and PNG under the experiment scratch path')
    parser.add_argument('--partial', action='store_true', help='preview the signed VisA and MVTec data')
    args = parser.parse_args()
    if args.partial and not args.preview:
        parser.error('--partial requires --preview')
    run(verify=args.verify, preview=args.preview, partial=args.partial)

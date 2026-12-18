"""Draw the P8 evaluation figures from the published, signed test tables."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import plots6 as st
from common6 import DS, hashfile
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
from plots6 import Line2D, csv_rows, np, plt, require

import axes as design

OUT = Path(__file__).resolve().parent / 'results/evaluation'
PREVIEW = st.R / 'tmp/scales_eval'
TITLES = dict(zip(design.PRIMARY, (
    'D1  正常近邻数', 'D1  不同来源图数', 'D1  残差倍率', 'D2  异常加权斜率', 'D3  高分池配额',
    'A1  正常近邻数', 'A2  视觉块编号', 'A3  第 16 块权重', 'A4  子空间秩', 'A5  窗口边长',
    'A  AP 模板权重', 'λ  异常项倍率', 'β  固定抑制', 'β  线性终值', 'β  进度曲线指数',
    'β  触顶邻居数', 'C  固定抑制', 'C  线性抑制',
), strict=True))
RANK = (('auroc', '宏 AUROC', st.BLUE, 'o'), ('ap', '宏 AP', st.PURPLE, 'D'))
OUTCOMES = (('auroc', '宏 AUROC'), ('ap', '宏 AP'), ('micro_tp', '微小检出'), ('fp', '正常误报'))
GATES = {'risk': '逐层峰值', 'spread': '异常度离散度'}
GATE_COLORS = {'risk': st.BLUE, 'spread': st.PURPLE}
BACKGROUND = {'lambda': 'λ  倍率', 'A': 'A  构造', 'D': 'D  构造',
              'beta': 'β  抑制方式', 'C': 'C  表示'}
DECREASE, SAME, INCREASE = '#b94827', '#dde5ec', '#007570'
COLOR = LinearSegmentedColormap.from_list(
    'p8-response', [DECREASE, '#f1beab', '#f8fafb', '#b0d9d0', '#00625b'])
COLOR.set_bad('#e5ecf2')
EPS = 2e-12


def read(path, keys, ds=None):
    require(path.is_file(), f'missing signed evaluation table: {path}')
    table = csv_rows(path)
    rows = {tuple(r[k] for k in keys): r for r in table}
    require(rows and len(rows) == len(table) and all(
        None not in r and None not in r.values() and (ds is None or r['dataset'] == ds)
        for r in table), f'{path}: empty, duplicate, malformed or foreign row')
    return rows


def checked_inventory(name, keys, expected):
    rows = read(OUT / (name + '.csv'), keys)
    require(len(rows) == len(expected), f'{name}: wrong inventory size')
    for spec in expected:
        key = tuple(str(spec[k]) for k in keys)
        require(key in rows and all(rows[key][k] == str(v) for k, v in spec.items()),
                f'{name}: inventory differs from the locked design at {key}')
    return rows


def close(a, b):
    return abs(float(a) - float(b)) <= EPS


def gate_groups(conditions):
    return tuple(sum(row[i] for _, row in conditions) for i in range(4))


class Evaluation:
    def __init__(self, ds, inventory):
        self.dataset = ds
        folder = OUT / ds

        def table(name, *keys):
            return read(folder / (name + '.csv'), keys, ds)

        quality = {arm: row for (arm,), row in table('quality', 'arm').items()}
        sources = table('source_tables', 'table')['quality',]
        receipts = table('run_receipts', 'role')
        self.protocol = receipts['protocol',]['protocol']
        quality_path = folder / 'quality.csv'
        require(len(self.protocol) == 64 and all(r['protocol'] == self.protocol for r in receipts.values())
                and receipts['report',]['sha256'] == sources['receipt_sha256']
                and quality.keys() == set(design.ARMS)
                and int(sources['rows']) == len(quality)
                and int(sources['bytes']) == quality_path.stat().st_size
                and sources['sha256'] == hashfile(quality_path), f'{ds}: quality differs from signed report')

        self.conditions = []
        for (phase, category), row in sorted(table('conditions', 'phase', 'category').items()):
            if phase == 'test':
                parts = tuple(int(row[k]) for k in ('risk_only', 'both', 'spread_only', 'neither'))
                n = int(row['images'])
                require(min(parts) >= 0 and n > 0 and sum(parts) == n
                        and parts[0] + parts[1] == int(row['risk_high'])
                        and parts[1] + parts[2] == int(row['spread_high']), f'{ds}/{category}: inconsistent gate totals')
                self.conditions.append((category, parts))
        r, b, s, neither = gate_groups(self.conditions)
        self.gate_total = r + b + s + neither
        high = {'risk': r + b, 'spread': s + b}
        require(self.gate_total == int(quality['ST']['normal']) + int(quality['ST']['positive']),
                f'{ds}: conditions do not cover the test cohort')

        self.levels = table('axis_levels', 'axis', 'index', 'metric')
        self.ranges = table('axis_ranges', 'axis', 'metric')
        metrics = (*[key for key, _ in OUTCOMES], 'tp', 'micro_at_05')
        require(self.ranges.keys() == set(product(design.AXES, metrics))
                and self.levels.keys() == {(*key, m) for key in inventory for m in metrics},
                f'{ds}: incomplete parameter tables')
        for (axis, index, metric), row in self.levels.items():
            spec, spread = inventory[axis, index], self.ranges[axis, metric]
            radius = float(spread['radius'])
            require(all(row[k] == spec[k] for k in spec) and close(row['score'], quality[row['arm']][metric])
                    and radius >= 0 and close(row['joint_max'], float(row['regret']) + radius)
                    and close(row['joint_min'], float(row['regret']) - radius),
                    f'{ds}/{axis}/{index}/{metric}: unexpected level, score or interval')
        for (axis, metric), row in self.ranges.items():
            size = len(design.AXES[axis])
            levels = [self.levels[axis, str(i), metric] for i in range(size)]
            score = [float(level['score']) for level in levels]
            regret = [float(level['regret']) for level in levels]
            best = min(score) if metric == 'fp' else max(score)
            direction = -1 if metric == 'fp' else 1
            require(int(row['n_levels']) == size and close(row['best_value'], best)
                    and all(close(r, direction * (best - v)) for r, v in zip(regret, score))
                    and close(row['range'], max(regret))
                    and close(row['range_lower'], max(0, max(regret) - float(row['radius']))),
                    f'{ds}/{axis}/{metric}: inconsistent width')

        self.switches = {arm: row for (arm,), row in table('switches', 'arm').items()}
        endpoints = table('endpoint_comparisons', 'arm', 'side')
        require(self.switches.keys() == design.SWITCHES.keys()
                and endpoints.keys() == set(product(design.PATHS, ('low', 'high'))), f'{ds}: incomplete switches')
        self.ap_joint = set()
        for arm, row in self.switches.items():
            rule = design.SWITCHES[arm]
            gate = rule['gate']
            require(all(row[k] == str(v) for k, v in rule.items()) and
                    (int(row['n_low']), int(row['n_high'])) == (self.gate_total - high[gate], high[gate]),
                    f'{ds}/{arm}: switch differs from the locked design')
            for metric, _ in OUTCOMES:
                sides = [float(quality[rule[end + '_arm']][metric]) for end in ('low', 'high')]
                ref = min(sides) if metric == 'fp' else max(sides)
                require(close(row[metric], quality[arm][metric]) and
                        close(row[metric + '_vs_better_endpoint'], float(row[metric]) - ref),
                        f'{ds}/{arm}/{metric}: inconsistent outcome')
            bounds = []
            for end in ('low', 'high'):
                ref = rule[end + '_arm']
                comparison = endpoints[arm, end]
                d = float(row['ap']) - float(quality[ref]['ap'])
                lo, hi = (float(comparison[f'ap_joint_{k}']) for k in ('low', 'high'))
                require(comparison['reference'] == ref and close(comparison['ap_delta'], d)
                        and lo <= d <= hi and close(d - lo, hi - d), f'{ds}/{arm}/{end}: bad AP endpoint interval')
                bounds.append(lo)
            if min(bounds) > 0:
                self.ap_joint.add(arm)


def tick(value):
    if isinstance(value, str):
        return {'base': '原始', 'raw': '乘积', 'rank': '秩'}[value]
    return f'{value:g}'


def ticks(ax, labels, limit, axis='x'):
    locations = np.unique(np.rint(np.linspace(0, len(labels) - 1, min(limit, len(labels)))).astype(int))
    labels = [labels[i] for i in locations]
    if axis == 'x':
        longest = max(map(len, labels))
        rotation = 59 if longest >= 5 else 43 if longest > 3 or len(labels) > 10 else 0
        ax.set_xticks(locations, labels, rotation=rotation)
    else:
        ax.set_yticks(locations, labels)


def header(fig, title, detail, data):
    scope = '两库预览' if len(data) < len(DS) else '三库测试'
    st.heading(fig, title, f'E006     /     P8     /     {scope}     /     {detail}')


def footnotes(fig, *notes):
    h = fig.get_figheight()
    for i, note in enumerate(reversed(notes)):
        fig.text(.032, (.18 + i * .21) / h, note, color=st.MUTE, fontsize=9.3)


def static_curves(data, names):
    n = len(names)
    h = 2.15 + n * 1.6
    fig, axs = plt.subplots(n, len(data), figsize=(14.8, h), squeeze=False)
    fig.subplots_adjust(left=.17, right=.975, top=1 - 1.52 / h, bottom=.83 / h, wspace=.22, hspace=.58)
    header(fig, '逐项改变参数时，异常排序如何变化？', '静态主轴 · 相对各轴首档的变化', data)
    handles = [Line2D([], [], color=c, marker=m, label=label) for _, label, c, m in RANK]
    handles.append(Line2D([], [], marker='o', markerfacecolor='white', color=st.MUTE, ls='',
                          label='距该库该轴实测最高值 ≤ 0.5 个百分点'))
    fig.legend(handles=handles, loc='center right', bbox_to_anchor=(.976, 1 - .69 / h),
               frameon=False, ncol=3, fontsize=9.2)
    for i, name in enumerate(names):
        opts = design.AXES[name]
        x = np.arange(len(opts))
        labels = list(map(tick, opts))
        changes = {}
        for ds, dsdata in data.items():
            for metric, _, _, _ in RANK:
                records = [dsdata.levels[name, str(k), metric] for k in x]
                scores = np.array([float(r['score']) for r in records])
                near = np.array([float(r['regret']) <= .005 + 1e-14 for r in records])
                changes[ds, metric] = (100 * (scores - scores[0]), near)
        all_y = np.concatenate([values for values, _ in changes.values()])
        margin = .15 * max(np.ptp(all_y), .4)
        pos = axs[i, 0].get_position()
        fig.text(.032, (pos.y0 + pos.y1) / 2, TITLES[name], weight='bold', fontsize=10.5, va='center')
        for j, (ds, _) in enumerate(data.items()):
            ax = axs[i, j]
            if not i:
                ax.set_title(ds, pad=11, weight='bold', fontsize=11.4)
            ax.set_ylim(all_y.min() - margin, all_y.max() + margin)
            ax.set_xlim(-.42, len(opts) - .58)
            ax.axhline(0, lw=.8, color=st.MUTE)
            ax.grid(axis='y')
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.tick_params(labelsize=8.6, pad=3)
            ticks(ax, labels, 11)
            for metric, _, color, mark in RANK:
                y, near = changes[ds, metric]
                ax.plot(x, y, lw=1.3, color=color, ls='' if design.KINDS[name] == 'category' else '-')
                ax.scatter(x, y, s=17, marker=mark, color=color, zorder=3)
                ax.scatter(x[near], y[near], s=19, marker=mark, facecolor='white', edgecolor=color,
                           lw=1.05, zorder=4)
    footnotes(fig, '纵轴为百分点，同一横排共用尺度。实测档位等距排列，较密轴仅标部分档值。C 按离散类别展示。',
              '空心仅标记满足指定差距的实测点。相邻档之间的表现未知，各轴同时半宽见 axis_ranges.csv。')
    return fig


def background_ranges(data):
    h = 7.4
    fig, axs = plt.subplots(2, len(data), figsize=(14.8, h), squeeze=False)
    fig.subplots_adjust(left=.145, right=.975, top=.746, bottom=.11, wspace=.24, hspace=.48)
    header(fig, '固定另外各项时，改变单项可带来多大的排序差？',
           '177 个静态条件背景 · 每组实测档位内的最高分减最低分', data)
    fig.legend(handles=[Line2D([], [], marker='o', color=st.MUTE, ls='', markerfacecolor=face, label=label)
                        for face, label in [('white', '同时下界为零'), (st.MUTE, '同时下界大于零')]],
               loc='center right', bbox_to_anchor=(.978, .831), frameon=False, ncol=2)
    for i, (metric, label, color, _) in enumerate(RANK):
        max_range = 100 * max(float(r['range']) for dsdata in data.values() for (a, m), r in dsdata.ranges.items()
                              if m == metric and a in design.WITNESS)
        for j, (ds, dsdata) in enumerate(data.items()):
            ax = axs[i, j]
            ax.set_title(f'{ds}   /   {label}', fontsize=11, pad=9)
            for y, (family, title) in enumerate(BACKGROUND.items()):
                group = sorted((dsdata.ranges[a, metric] for a, typ in design.WITNESS.items() if family == typ),
                               key=lambda r: (float(r['range']), r['axis']))
                for k, row in enumerate(group):
                    yy = y + (k % 5 - 2) * .105
                    filled = float(row['range_lower']) > 0
                    ax.scatter(100 * float(row['range']), yy, s=18, facecolor=color if filled else 'white',
                               edgecolor=color, lw=.8, zorder=3)
                if not j:
                    ax.text(-.057, y, f'{title}  ({len(group)})', transform=ax.get_yaxis_transform(),
                            ha='right', va='center', color=st.MUTE, fontsize=9)
            ax.set(xlim=(-.03 * max_range, 1.05 * max_range), ylim=(4.52, -.52), yticks=[])
            ax.set_xlabel('实测分差，百分点', fontsize=9.3)
            ax.grid(axis='x')
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    footnotes(fig, '每点固定一组其他参数。括号内是每类背景数。背景间共享评分，图点不对应独立实验。')
    return fig


def switch_surfaces(data, names, norm):
    h = 3.05 + len(names) * 2.5
    fig, axs = plt.subplots(len(names), 2 * len(data), figsize=(15.8, h), squeeze=False)
    fig.subplots_adjust(left=.164, right=.975, top=1 - 1.48 / h, bottom=1.48 / h, wspace=.22, hspace=.31)
    header(fig, '条件低、高采用不同档位时，宏 AP 怎样变化？',
           '有向切换 · 相对较优静态端点的变化', data)
    for j, (ds, _) in enumerate(data.items()):
        left, right = axs[0, 2*j].get_position(), axs[0, 2*j+1].get_position()
        fig.text((left.x0 + right.x1) / 2, 1 - 1.075 / h, ds, ha='center', weight='bold', fontsize=11.3)
    for i, name in enumerate(names):
        values = tuple(design.AXES[name])
        labels = list(map(tick, values))
        first = axs[i, 0].get_position()
        fig.text(.032, (first.y0 + first.y1) / 2, TITLES[name], va='center', weight='bold', fontsize=10.5)
        for j, (_, dsdata) in enumerate(data.items()):
            for k, (gate, label) in enumerate(GATES.items()):
                ax = axs[i, j * 2 + k]
                z = np.full((len(values), len(values)), np.nan)
                marks = []
                for y, low in enumerate(values):
                    for x, high in enumerate(values):
                        if x != y:
                            arm = design.IDENTITY[gate, design.AXES[name][low], design.AXES[name][high]]
                            z[y, x] = 100 * float(dsdata.switches[arm]['ap_vs_better_endpoint'])
                            if arm in dsdata.ap_joint:
                                marks.append((x, y))
                image = ax.imshow(z, cmap=COLOR, norm=norm, aspect='equal', interpolation='nearest')
                if marks:
                    x, y = zip(*marks)
                    ax.scatter(x, y, s=11, facecolor='white', edgecolor=st.INK, lw=.55)
                if not i:
                    ax.set_title(label, fontsize=8.8, color=GATE_COLORS[gate], pad=6)
                longest = max(map(len, labels))
                ticks(ax, labels, 4 if longest >= 5 else 5 if longest == 4 else 8)
                if not k:
                    ticks(ax, labels, 9, 'y')
                else:
                    ax.set_yticks([])
                ax.tick_params(labelsize=7.8, pad=1.4)
    fig.text(.126, .52, '条件低时采用的档位', color=st.MUTE, rotation=90, va='center', ha='center')
    fig.text(.555, 1.11 / h, '条件高时采用的档位', color=st.MUTE, ha='center')
    scale = fig.add_axes([.315, .72 / h, .43, .13 / h])
    bars = [-norm.vmax, -2, -.5, 0, .5, 2, norm.vmax]
    bar = fig.colorbar(image, cax=scale, orientation='horizontal', ticks=sorted(set(b for b in bars if abs(b) <= norm.vmax)),
                       format=StrMethodFormatter('{x:g}'))
    bar.outline.set_visible(False)
    scale.tick_params(labelsize=8, pad=1)
    fig.text(.76, .78 / h, '百分点', color=st.MUTE, fontsize=9, va='center')
    footnotes(fig, '绿色优于两端，橙色落后于较优端。灰色对角线为同档。亮度按对称对数尺度，较密轴仅标部分档值。',
              '白点表示相对低端、高端分别计算的 AP 族内同时下界均大于零。上下三角对应不同分配方向。')
    return fig


def conditions_figure(data):
    h = 8.35
    fig = plt.figure(figsize=(14.8, h))
    grid = fig.add_gridspec(2, 2, left=.134, right=.976, top=.795, bottom=.112,
                           height_ratios=(len(data), 13), hspace=.39, wspace=.29)
    header(fig, '逐层峰值和异常度离散度，哪些图进入高侧？', '测试图的条件命中与重叠', data)
    labels = ('仅峰值高', '两项均高', '仅离散度高', '两项均低')
    colors = (st.BLUE, st.TEAL, st.PURPLE, '#e4ebf1')
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
               loc='center right', bbox_to_anchor=(.976, .867), ncol=4, frameon=False)

    def draw(ax, groups, max_rows, threshold):
        for y, (_, parts) in enumerate(groups):
            n = sum(parts)
            left = 0.
            for color, count in zip(colors, parts):
                pct = count / n
                ax.barh(y, pct, left=left, color=color, height=.6, edgecolor='white', lw=.5, zorder=2)
                if pct >= threshold:
                    ax.text(left + pct / 2, y, f'{pct:.0%}', ha='center', va='center', fontsize=8.5,
                            color=st.INK if color == colors[-1] else 'white', zorder=3)
                left += pct
        ax.set(yticks=range(len(groups)), yticklabels=[g[0].replace('_', ' ') for g in groups],
               xlim=(0, 1), ylim=(max_rows - .55, -.55), xticks=np.linspace(0, 1, 5))
        ax.tick_params(labelsize=9, pad=4)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis='x')

    combined = fig.add_subplot(grid[0, :])
    names = [(f'{ds}   {item.gate_total:,} 张', gate_groups(item.conditions)) for ds, item in data.items()]
    combined.set_title('各库合计', loc='left', fontsize=11.4, weight='bold', pad=7)
    draw(combined, names, len(names), .045)
    max_rows = max(len(data[ds].conditions) for ds in DS[:2])
    for j, ds in enumerate(DS[:2]):
        ax = fig.add_subplot(grid[1, j])
        ax.set_title(f'{ds}   /   按产品', fontsize=11.1, weight='bold', pad=10, loc='left')
        draw(ax, data[ds].conditions, max_rows, .12)
    footnotes(fig, '峰值条件沿用 P4。第 8、16、24 块的偏离峰值逐层标准化后等权平均，再按正常参考标准化。z ≥ 2 时进入高侧。',
              '离散度高表示原异常度四分位距严格超过该产品正常参考逐图留出的四分位距中位数。分母为本行测试图数。')
    return fig


def outcome_figure(data):
    h = 7.2
    fig, axs = plt.subplots(1, len(data), figsize=(14.8, h), squeeze=False)
    fig.subplots_adjust(left=.124, right=.978, top=.726, bottom=.12, wspace=.22)
    header(fig, '两类条件下，有多少切换改善或退步？', '全部有向切换 · 逐指标相对两侧静态配置中较优者', data)
    legend = [('退步', DECREASE), ('持平', SAME), ('改善', INCREASE)]
    fig.legend(handles=[Patch(color=c, label=l) for l, c in legend], loc='center', bbox_to_anchor=(.5, .846),
               ncol=3, frameon=False)
    for j, (ax, (ds, dsdata)) in enumerate(zip(axs[0], data.items())):
        ax.set_title(ds, weight='bold', fontsize=11.4, pad=13)
        for i, (metric, label) in enumerate(OUTCOMES):
            for k, (gate, short) in enumerate(GATES.items()):
                values = [float(row[metric + '_vs_better_endpoint']) for row in dsdata.switches.values()
                          if row['gate'] == gate]
                direction = -1 if metric == 'fp' else 1
                counts = Counter(int(direction * v > EPS) - int(direction * v < -EPS) for v in values)
                y = 2.75 * i + k
                if not j:
                    ax.text(-.035, y, short, ha='right', va='center', fontsize=8.6, color=GATE_COLORS[gate],
                            transform=ax.get_yaxis_transform())
                left = 0.
                for status, (_, color) in zip((-1, 0, 1), legend):
                    n = counts[status]
                    frac = n / len(values)
                    ax.barh(y, frac, left=left, height=.56, color=color, edgecolor='white', lw=.55, zorder=2)
                    if frac >= .105:
                        ax.text(left + frac / 2, y, str(n), ha='center', va='center', fontsize=8.8,
                                color=st.INK if status == 0 else 'white')
                    left += frac
            if not j:
                ax.text(-.224, i * 2.75 + .5, label, transform=ax.get_yaxis_transform(),
                        va='center', weight='bold', fontsize=10.4)
            if i:
                ax.axhline(2.75 * i - .87, color=st.GRIDLINE, lw=.65)
        ax.set(xlim=(0, 1), ylim=(9.74, -.55), yticks=[], xticks=np.linspace(0, 1, 5))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis='x')
    footnotes(fig, '每条以同信号的 1,178 个切换为分母，条内数字为组合数。误报减少计为改善，其余指标增大计为改善。',
              '各指标分别和自己的较优端点比较。颜色按点估计判断，组合间共享样本与静态读出。')
    return fig


def plot(args):
    inventory = checked_inventory('axis_inventory', ('axis', 'index'), design.levels())
    checked_inventory('switch_inventory', ('axis', 'gate', 'low_value', 'high_value'), design.ALIASES)
    selected = DS[:2] if args.partial else DS
    data = {ds: Evaluation(ds, inventory) for ds in selected}
    require(len({item.protocol for item in data.values()}) == 1, 'evaluation tables use different P8 protocols')
    preview = PREVIEW / ('partial' if args.partial else 'full') if args.preview else None
    st.configure()
    st.FIGS = OUT / 'figures' if preview is None else preview

    def save(name, title, fig):
        print(name, st.display(fig, name, 'E006 P8 ' + title, verify=args.verify,
                               preview=None if args.verify else preview), flush=True)

    for i in range(0, len(design.PRIMARY), 6):
        save(f'static_axes_{i//6+1}', 'static parameter curves', static_curves(data, design.PRIMARY[i:i+6]))
    save('static_backgrounds', 'conditional static parameter ranges', background_ranges(data))
    span = max(abs(float(row['ap_vs_better_endpoint'])) for dsdata in data.values() for row in dsdata.switches.values())
    limit = max(3, int(np.ceil(100 * span)))
    norm = SymLogNorm(linthresh=.20, linscale=.48, vmin=-limit, vmax=limit)
    for i in range(0, len(design.PRIMARY), 3):
        save(f'switch_ap_{i//3+1}', 'directed switching AP response',
             switch_surfaces(data, design.PRIMARY[i:i+3], norm))
    save('conditions', 'test-condition overlap', conditions_figure(data))
    save('switch_outcomes', 'directed switching outcomes', outcome_figure(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='regenerate SVG bytes in memory and compare')
    parser.add_argument('--preview', action='store_true', help='write SVG and PNG into the temporary preview folder')
    parser.add_argument('--partial', action='store_true', help='preview VisA and MVTec while KSDD2 is pending')
    args = parser.parse_args()
    if args.partial and not args.preview:
        parser.error('--partial requires --preview')
    plot(args)


if __name__ == '__main__':
    main()

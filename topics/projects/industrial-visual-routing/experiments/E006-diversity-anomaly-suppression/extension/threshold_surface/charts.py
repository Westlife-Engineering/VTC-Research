"""Draw the accepted P34 threshold regions and rectangle stability curves."""

from argparse import ArgumentParser
from collections import Counter
import csv
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MultipleLocator, PercentFormatter

from common6 import DS, R, hashfile, load, require, run_dir, sha
import plots6 as style
from plots6 import plt

OUT = Path(__file__).resolve().parent / 'results'
ROOT = R / 'extension/threshold_surface'
PREVIEW = R / 'tmp/p34-charts-preview'
RECEIPTS = {
    'ranges/accepted.json': '3d2b226ba0865f116110cbb2f36aee1fa46f924316fc84a2e1d4a296cc0e54cc',
    'intersection.json': '05ad79ca6c1a45621c3ff4273487bab1504f0ff37bd0d9f7876678456a8f8508',
    'report.json': '7bb9d03bdb6fa59d8233eb2dff45b0d6ffca26d4fdd3d74b5b2625f095f1b12a',
}
RISKS = ('MS0296', 'MS0297', 'MS0298')
RISK_WEIGHTS = ('−1', '−0.5', '0')
RISK_COLORS = (style.INDIGO, style.TEAL, style.PURPLE)
MAIN = 'RGD341'
OTHER = 'RGD093'
SCOPES = ('full', 'drop_both')
SCOPE_LABELS = ('原样完整通过', '原样完整通过且单删留余量')
DRAWS = 2000
HALF = DRAWS // 2
U_VIEW = (.424, .462)
T_VIEW = (1.14, 1.31)
GRAY = '#e9eff3'
REGION_CMAP = LinearSegmentedColormap.from_list('p34-region', ('#a7dfd2', '#27978b', '#094a54'))
REGION_NORM = Normalize(.50, .535)
POINT_STYLE = (0, (4, 2.2))


def read_receipt(name):
    path = ROOT / name
    require(hashfile(path) == RECEIPTS[name], f'P34 receipt {name}')
    return load(path)


def read_tables(*receipts):
    tables = {}
    for receipt in receipts:
        for name, spec in receipt['tables'].items():
            path = OUT / 'paired' / (name + '.csv')
            raw = path.read_bytes()
            require(len(raw) == spec['bytes'] and sha(raw) == spec['sha256'], f'P34 CSV hash {name}')
            rows = list(csv.DictReader(StringIO(raw.decode('utf-8'))))
            require(name not in tables and len(rows) == spec['rows'], f'P34 CSV rows {name}')
            tables[name] = rows
    return tables


def read_axes(accepted):
    native = run_dir('two-thresholds')
    path = native / 'accepted.json'
    require(hashfile(path) == accepted['sources']['native'], 'P34 native receipt')
    native_receipt = load(path)
    path = native / 'inputs.json'
    require(hashfile(path) == native_receipt['inputs'], 'P34 native inputs')
    inputs = load(path)
    path = native / 'axes.npz'
    require(hashfile(path) == inputs['axes'], 'P34 exact threshold axes')
    with np.load(path, allow_pickle=False) as archive:
        axes = {k: archive[k] for k in ('CP31', *RISKS)}
    for name, axis in axes.items():
        require(axis.ndim == 1 and np.isfinite(axis[:-1]).all() and np.isposinf(axis[-1])
                and (np.diff(axis) > 0).all(), f'P34 ascending {name} breakpoints')
    return axes


def read_array(accepted, name):
    path = ROOT / 'ranges' / (name + '.npy')
    require(hashfile(path) == accepted['files'][name], f'P34 array hash {name}')
    return np.load(path, mmap_mode='r', allow_pickle=False)


def portfolio_key(row):
    return row['risk'], int(row['line']), row['scope'], int(row['over']), row['method']


def indexed(rows, key):
    result = {key(row): row for row in rows}
    require(len(result) == len(rows), 'P34 unique table keys')
    return result


def bounds(row):
    return tuple(float(row[k]) for k in ('u_open', 'u_closed', 't_open', 't_closed'))


def format_pct(wins):
    return f'{int(wins) / DRAWS:.2%}'


class Evidence:
    def __init__(self):
        ranges = read_receipt('ranges/accepted.json')
        intersection = read_receipt('intersection.json')
        report = read_receipt('report.json')
        require(intersection['spec']['ranges'] == report['spec']['ranges'] == RECEIPTS['ranges/accepted.json'],
                'P34 common accepted range')
        tables = read_tables(ranges, intersection, report)
        self.axes = read_axes(ranges)
        self.u = self.axes['CP31']
        self.loc = read_array(ranges, 'loc')
        self.weak = read_array(ranges, 'weak')
        n = ranges['summary']['positions']
        require(self.loc.shape == (n, 5) and self.weak.shape == (n,)
                and self.loc.dtype.kind in 'iu' and self.weak.dtype.kind in 'iu', 'P34 replay array shapes')
        self.axis, self.line, self.state, _, self.strong = self.loc.T
        passed = self.weak > HALF
        require(int(self.weak.max()) == ranges['summary']['best_min']
                and int(passed.sum()) == ranges['summary']['strict']
                and int(self.strong[passed].sum()) == ranges['summary']['strict_drop_both'],
                'P34 replay array aggregates')
        self.panels = indexed(tables['panels'], lambda r: (r['risk'], int(r['line'])))
        self.lines = {r['arm']: int(r['line']) for r in tables['panels'] if r['arm'] != 'all'}
        self.point_floors = tuple(n for n in ranges['spec']['floors'] if n >= HALF)
        self.same_floors = tuple(intersection['spec']['floors'])
        self.common_floors = tuple(n for n in self.point_floors if n in self.same_floors)
        self.point = indexed(tables['rectangles'], portfolio_key)
        self.same = indexed(tables['same_draw_rectangles'], portfolio_key)
        self.retested = indexed([r for r in tables['same_draw_tests'] if r['source'] == 'P34'], portfolio_key)
        require(self.point.keys() == self.retested.keys(), 'P34 every pointwise maximum has a whole-region replay')
        self.check_boxes()
        self.check_majority(tables)
        self.representatives = tables['representatives']

    def check_boxes(self):
        for key, row in self.point.items():
            tested = self.retested[key]
            require(bounds(row) == bounds(tested) and row['cells'] == tested['cells']
                    and row['minimum'] == tested['point_min'] and row['maximum'] == tested['point_max'],
                    'P34 matching whole-region replay')
        for grouping in (self.same, self.retested):
            for key, row in grouping.items():
                triple = [int(row[d + '_same']) for d in DS]
                require(min(triple) == int(row['same_min']) <= int(row['point_min'])
                        and 0 <= min(triple) <= max(triple) <= DRAWS
                        and (key[2] != 'drop_both' or row['all_strong'] == '1'), 'P34 whole-region minimum and margins')
                if grouping is self.same:
                    require(int(row['same_min']) > key[3], 'P34 strictly cleared whole-region floor')
        for grouping in (self.point, self.same):
            for (risk, _, _, _, _), row in grouping.items():
                t = self.axes[risk]
                u1, u2, t1, t2 = (int(row[k]) for k in ('u_first', 'u_last', 't_first', 't_last'))
                u_lo = self.u[u1 - 1] if u1 else -np.inf
                t_lo = t[t1 - 1] if t1 else -np.inf
                du, dt = self.u[u2] - u_lo, t[t2] - t_lo
                require(bounds(row) == (u_lo, self.u[u2], t_lo, t[t2])
                        and float(row['du']) == du and float(row['dt']) == dt
                        and float(row['area']) == du * dt
                        and int(row['cells']) == (u2 - u1 + 1) * (t2 - t1 + 1),
                        'P34 box size in real coordinates')

    def check_majority(self, tables):
        totals = Counter()
        last = -1
        for name in sorted(k for k in tables if k.startswith('majority-')):
            for row in tables[name]:
                risk, line = row['risk'], int(row['line'])
                lo, hi = int(row['first']), int(row['last'])
                slot = int(row['u_bin'])
                first_t, last_t = int(self.state[lo]), int(self.state[hi])
                rates, margins = self.weak[lo:hi + 1], self.strong[lo:hi + 1]
                t = self.axes[risk]
                u0, u1, t0, t1 = bounds(row)
                require(last < lo <= hi and last_t - first_t == hi - lo and len(rates) == int(row['strict'])
                        and self.axis[lo] == self.axis[hi] == RISKS.index(risk) * len(self.u) + slot
                        and self.line[lo] == self.line[hi] == line and rates.min() > HALF
                        and int(margins.sum()) == int(row['strict_drop_both'])
                        and (u0, u1, t0, t1) == (self.u[slot - 1], self.u[slot], t[first_t - 1], t[last_t]),
                        'P34 accepted majority intervals')
                if line == self.lines[MAIN]:
                    require(U_VIEW[0] <= u0 < u1 <= U_VIEW[1] and T_VIEW[0] <= t0 < t1 <= T_VIEW[1],
                            'P34 view includes every RGD341 majority cell')
                totals[risk, line, 'strict'] += len(rates)
                totals[risk, line, 'strict_drop_both'] += int(margins.sum())
                last = hi
        for (risk, line), row in self.panels.items():
            if line >= 0:
                for field in ('strict', 'strict_drop_both'):
                    require(totals[risk, line, field] == int(row[field] or 0), 'P34 majority panel totals')

    def boxes(self, risk, arm, scope):
        key = (risk, self.lines[arm], scope, HALF, 'area')
        return self.point[key], self.same[key], self.retested[key]

    def peak(self):
        panel = self.panels['MS0298', self.lines[MAIN]]
        point = int(panel['best_position'])
        row, = [r for r in self.representatives if r['sample'] == 'maximum' and int(r['position']) == point]
        u1, u2, t1, t2 = bounds(row)
        return (u1 + u2) / 2, (t1 + t2) / 2, format_pct(self.weak[point])

    def surface(self, risk):
        """Coalesce only adjacent cells with the same appearance along the risk axis."""
        t = self.axes[risk]
        edges_u = np.r_[-np.inf, self.u]
        edges_t = np.r_[-np.inf, t]
        base = RISKS.index(risk) * len(self.u)
        u0, u1 = np.searchsorted(self.u, U_VIEW)
        t0, t1 = np.searchsorted(t, T_VIEW)
        a, b = np.searchsorted(self.axis, (base + u0, base + u1 + 1))
        state = self.state[a:b]
        take = a + np.flatnonzero((self.line[a:b] == self.lines[MAIN]) & (t0 <= state) & (state <= t1))
        us, ts = self.axis[take] - base, self.state[take]
        wins, strong = self.weak[take], self.strong[take]
        color = np.maximum(wins, HALF)
        for scope in SCOPES:
            mask = (strong > 0) if scope == 'drop_both' else slice(None)
            x, y, c = us[mask], ts[mask], color[mask]
            split = np.where((x[:-1] != x[1:]) | (y[1:] != y[:-1] + 1) | (c[:-1] != c[1:]))[0]
            start, stop = np.r_[0, split + 1], np.r_[split, len(x) - 1]
            left, right = np.clip(edges_u[x[start]], *U_VIEW), np.clip(edges_u[x[stop] + 1], *U_VIEW)
            bottom, top = np.clip(edges_t[y[start]], *T_VIEW), np.clip(edges_t[y[stop] + 1], *T_VIEW)
            xy = np.stack((np.column_stack((left, bottom)), np.column_stack((right, bottom)),
                           np.column_stack((right, top)), np.column_stack((left, top))), axis=1)
            level = c[start] / DRAWS
            colors = REGION_CMAP(REGION_NORM(level))
            colors[level <= .5] = to_rgba(GRAY)
            yield PolyCollection(xy, facecolors=colors, edgecolors='none', antialiaseds=False, rasterized=True)


def heading(fig, title, lead):
    style.heading(fig, title, lead, width=.057)


def note(fig, y, text):
    fig.text(.057, y, text, fontsize=8.8, color=style.MUTE)


def outline(ax, row, **style_args):
    u0, u1, t0, t1 = bounds(row)
    ax.add_patch(Rectangle((u0, t0), u1 - u0, t1 - t0, fill=False, zorder=4, **style_args))


def regions(evidence):
    fig, axes = plt.subplots(2, 3, figsize=(14.8, 9.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.971, top=.778, bottom=.159, hspace=.36, wspace=.14)
    heading(fig, '两道阈值同时移动时，哪些区域能保持过半？',
            'E006 / P34　　RGD341　　分散高风险使用 A5 3×3　　集中度 CP31')
    legend = [Patch(facecolor=GRAY, edgecolor='none', label='符合该行原样条件，逐点重抽 ≤50%'),
              Line2D([], [], color=style.ORANGE, lw=1.7, ls=POINT_STYLE, label='逐点过半的最大面积矩形'),
              Line2D([], [], color=style.INK, lw=1.5, label='整片过半的最大面积矩形')]
    fig.legend(handles=legend, loc='upper left', bbox_to_anchor=(.054, .884), frameon=False, ncol=3,
               fontsize=9.9, handlelength=2.7, columnspacing=1.8)
    cax = fig.add_axes([.763, .853, .198, .012])
    scalar = plt.cm.ScalarMappable(norm=REGION_NORM, cmap=REGION_CMAP)
    fig.colorbar(scalar, cax=cax, orientation='horizontal', ticks=(.50, .51, .52, .53),
                 format=PercentFormatter(1, decimals=0))
    cax.set_title('逐点重抽胜出比例（三库最低）', color=style.MUTE, fontsize=9.4, pad=5)
    cax.tick_params(labelsize=8.6, pad=1)

    for row, scope in enumerate(SCOPES):
        pos = axes[row, 0].get_position()
        fig.text(.08, pos.y1 + .025, SCOPE_LABELS[row], fontweight='bold', fontsize=11)
        axes[row, 0].set_ylabel('风险阈值 t')
    for j, (risk, g, color) in enumerate(zip(RISKS, RISK_WEIGHTS, RISK_COLORS, strict=True)):
        pos = axes[0, j].get_position()
        fig.text((pos.x0 + pos.x1) / 2, .807, f'{risk}   /   g = {g}', color=color, ha='center',
                 fontweight='bold', fontsize=12.3)
        for row, (scope, fill) in enumerate(zip(SCOPES, evidence.surface(risk), strict=True)):
            ax = axes[row, j]
            ax.add_collection(fill)
            ax.set(xlim=U_VIEW, ylim=T_VIEW, xticks=(.43, .44, .45, .46),
                   yticks=(1.15, 1.20, 1.25, 1.30))
            ax.grid(axis='both', alpha=.55)
            point, same, retested = evidence.boxes(risk, MAIN, scope)
            outline(ax, same, edgecolor=style.INK, linewidth=1.65)
            outline(ax, point, edgecolor=style.ORANGE, linewidth=1.4, linestyle=POINT_STYLE)
            label = f'逐点矩形整片复验 {format_pct(retested["same_min"])}'
            ax.text(.03, .95, label, transform=ax.transAxes, va='top', color=style.INK, fontsize=8.6,
                    bbox=dict(fc='white', ec='none', alpha=.91, pad=2))
            if row == 1:
                ax.set_xlabel('集中度阈值 u')
            if row == 0 and risk == 'MS0297':
                ax.annotate(f'整片过半宽度\nΔu {float(same["du"]):.5f} · Δt {float(same["dt"]):.5f}',
                            (float(same['u_closed']), float(same['t_open'])), xytext=(.447, 1.170),
                            arrowprops=dict(arrowstyle='-', color=style.INK, lw=.8),
                            color=style.INK, fontsize=8.7, va='center',
                            bbox=dict(fc='white', ec='none', alpha=.94, pad=2), zorder=5)
            if row == 0 and risk == 'MS0298':
                u, t, peak = evidence.peak()
                ax.scatter([u], [t], s=30, color=style.GOLD, edgecolors='white', linewidth=.85, zorder=6)
                ax.annotate('逐点峰值 ' + peak, (u, t), xytext=(.4435, 1.196),
                            arrowprops=dict(arrowstyle='-', color=style.GOLD, lw=1),
                            color=style.INK, fontsize=9, bbox=dict(fc='white', ec='none', alpha=.94, pad=2),
                            zorder=6)

    note(fig, .105, '每格宽度来自真实变点，左开右闭。显示过半区域附近的共同坐标范围，白色表示未符合该行原样条件。')
    note(fig, .081, '单删留余量要求 VisA、MVTec 各自在对称删去任一产品后，微小检出至少多 2 张、正常误报至少少 1 张。')
    note(fig, .057, '每库 2,000 次配对重抽，每次判定是否同时胜 24 项。整片判定先在各库找全矩形共同胜出的重抽，再取三库最低比例。')
    note(fig, .033, '同一开发样本上的阈值扫描。矩形面积由参数间距决定。来源  ranges/accepted.json、paired/same_draw_tests.csv、paired/same_draw_rectangles.csv。')
    return fig


MEASURES = (('area', '最大面积  Δu × Δt（×10⁵）'),
            ('scaled_width', '最大双向宽度  min(1,000 Δu, 100 Δt)'))


def box_size(row, method):
    if row is None:
        return 0.
    if method == 'area':
        return 1e5 * float(row['area'])
    return min(1000 * float(row['du']), 100 * float(row['dt']))


def curves(evidence):
    fig, axes = plt.subplots(2, 2, figsize=(14.1, 9.5), sharex=True, sharey='row')
    fig.subplots_adjust(left=.086, right=.962, top=.748, bottom=.205, hspace=.34, wspace=.11)
    heading(fig, '抬高重抽保持率下限以后，最大矩形还能有多大？',
            'E006 / P34　　RGD341 主曲线　　RGD093 作为另一组低风险与集中高风险动作')
    handles = [Line2D([], [], color=c, marker='o', markersize=4, label=r) for r, c in zip(RISKS, RISK_COLORS, strict=True)]
    handles.extend((
        Line2D([], [], color=style.INK, ls=POINT_STYLE, marker='o', mfc='white', ms=5, label='逐点'),
        Line2D([], [], color=style.INK, marker='s', ms=4, label='整片同次'),
        Line2D([], [], color=style.MUTE, marker='D', linestyle='none', ms=5, label='RGD093 · MS0297（两判据重合）'),
    ))
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.054, .872), ncol=6, frameon=False,
               fontsize=9.8, handletextpad=.55, columnspacing=1.38)
    for j, scope in enumerate(SCOPES):
        axes[0, j].set_title(SCOPE_LABELS[j], loc='left', pad=12, fontweight='bold', fontsize=12.2)
        for i, (method, label) in enumerate(MEASURES):
            ax = axes[i, j]
            ax.grid(axis='both')
            for risk, color in zip(RISKS, RISK_COLORS, strict=True):
                for table, marker, line in ((evidence.same, 's', '-'), (evidence.point, 'o', POINT_STYLE)):
                    prefix = (risk, evidence.lines[MAIN], scope)
                    floors = evidence.common_floors
                    y = [box_size(table.get((*prefix, floor, method)), method) for floor in floors]
                    ax.plot(np.asarray(floors) / DRAWS, y, color=color, lw=1.65, marker=marker, ls=line,
                            ms=5.5 if table is evidence.point else 3.7, mfc='none' if table is evidence.point else color,
                            zorder=3)
            if scope == 'full':
                key = ('MS0297', evidence.lines[OTHER], scope, HALF, method)
                other = box_size(evidence.point[key], method)
                require(other == box_size(evidence.same[key], method), 'P34 RGD093 over-half maxima agree')
                ax.plot(.50, other, marker='D', color=style.MUTE, markeredgecolor='white', ms=6, zorder=5)
            ax.set_xlim(.4988, .5312)
            ax.set_ylim((-1.42, 36) if method == 'area' else (-.24, 5.95))
            ax.set_xticks(np.asarray(evidence.common_floors) / DRAWS)
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
            ax.yaxis.set_major_locator(MultipleLocator(10 if method == 'area' else 2))
            if j == 0:
                ax.set_ylabel(label)
            if i == 1:
                ax.set_xlabel('严格超过的重抽胜出比例下限')

    note(fig, .147, '逐点和整片各自寻优。逐点允许各参数位的胜出重抽不同。整片要求矩形内所有参数位在同一次重抽均胜。')
    note(fig, .123, '每库 2,000 次配对重抽，计数后取三库最低比例。纵轴 0 表示无合格矩形。连线连接两种判据都已求解的门槛。')
    note(fig, .099, 'RGD093 只有 MS0297 在 50% 门槛有过半矩形，两种判据皆为 50.30%；加入单删余量后无过半矩形。')
    note(fig, .075, '单删余量取原样。VisA、MVTec 各自在对称删去任一产品后，仍须至少多检出 2 张微小异常、少误报 1 张正常图。')
    note(fig, .051, '面积和双向宽度按真实变点换算。使用同一开发样本扫描阈值。来源  paired/rectangles.csv、paired/same_draw_rectangles.csv。')
    return fig


def render(preview, verify):
    style.configure()
    evidence = Evidence()
    charts = (('threshold-regions', regions), ('stability-curves', curves))
    if preview:
        PREVIEW.mkdir(parents=True, exist_ok=True)
    for name, chart in charts:
        fig = chart(evidence)
        with BytesIO() as stream:
            fig.savefig(stream, format='svg', dpi=180, metadata={
                'Date': None, 'Title': 'P34 | ' + name, 'Creator': 'VTC Research / E006',
            })
            raw = stream.getvalue()
        require(len(raw) < 5_000_000, f'P34 SVG exceeds 5 MB {name}')
        path = (PREVIEW if preview else OUT) / (name + '.svg')
        if preview:
            path.write_bytes(raw)
            fig.savefig(path.with_suffix('.png'), dpi=112)
        elif verify or path.exists():
            require(path.read_bytes() == raw, f'P34 SVG drift {name}')
        else:
            with path.open('xb') as f:
                f.write(raw)
        plt.close(fig)
        print(path, len(raw), sha(raw), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preview', action='store_true')
    mode.add_argument('--verify', action='store_true')
    options = parser.parse_args()
    render(options.preview, options.verify)

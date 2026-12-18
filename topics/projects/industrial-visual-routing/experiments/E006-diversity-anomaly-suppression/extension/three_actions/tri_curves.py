"""P29 figures from the accepted replay profile and paired statistics tables."""

from argparse import ArgumentParser
from csv import DictReader
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
import json
from math import isfinite
import os
from pathlib import Path

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
DATASETS = ('VisA', 'MVTec', 'KSDD2')
ROLES = ('W', 'W2', 'W2B', 'GU', 'GB', 'Rev', 'L', 'U', 'B', 'Bm')
REPS = 2000
INK, MUTED, GRID = '#152c40', '#466177', '#e1e9ee'
TEAL, ORANGE, INDIGO, GOLD = '#007c78', '#be5328', '#4054a2', '#9c6816'
PALE_TEAL, PALE_RED = '#e7f4ef', '#f8ebe6'
DATASET_COLORS = dict(zip(DATASETS, (INDIGO, ORANGE, TEAL), strict=True))
SCOPES = (
    ('full_all', 'Beats three simpler rules'),
    ('drop_all', 'Beats three simpler rules\n+ deletion margins'),
    ('drop_U_W2', 'Beats G$_U$ and W2\n+ deletion margins'),
)
DOSE_FLAGS = (
    ('Full replay criteria', 'W_full'),
    ('Product-deletion margins', 'drop_both'),
    ('Both H sides ≥5%', 'interior'),
    ('W beats G$_U$', 'beat_GU'),
    ('W beats G$_B$', 'beat_GB'),
    ('W beats W2', 'beat_W2'),
    ('W beats W2B', 'beat_W2B'),
    ('W beats reversed sides', 'beat_Rev'),
    ('W beats all static rules', 'static'),
    ('W beats Bm score shift', 'beat_Bm'),
)


@dataclass
class Replay:
    overview: list[dict]
    aliases: dict
    quality: dict
    provenance: dict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def signed_csv(path, record):
    raw = path.read_bytes()
    require(len(raw) == record['bytes'] and sha(raw) == record['sha256'],
            f'CSV differs from receipt: {path}')
    rows = list(DictReader(StringIO(raw.decode('utf-8'), newline='')))
    require(len(rows) == record['rows'], f'CSV row count differs from receipt: {path}')
    return rows


def accepted_replay(receipts, stage, expected):
    root = OUT / 'replay' / stage
    profile_path = receipts / ('replay-' + stage) / 'accepted.json'
    profile_bytes = profile_path.read_bytes()
    profile = json.loads(profile_bytes)
    stats_path = receipts / ('paired-' + stage) / 'accepted.json'
    stats_bytes = stats_path.read_bytes()
    stats = json.loads(stats_bytes)
    design = profile['design']
    encoded = json.dumps(design, allow_nan=False, separators=(',', ':'), sort_keys=True).encode()
    require(profile['stamp'] == stats['stamp'] == sha(encoded)
            and design['stage'] == stage and design['roles'] == list(ROLES)
            and design['replicates'] == stats['repetitions'] == REPS,
            f'Paired and profile receipts disagree: {stage}')
    require(stats['script'] == sha((HERE / 'tri_stats.py').read_bytes())
            and stats['basic'] == sha((HERE.parent / 'concentration/cp_stats.py').read_bytes())
            and set(stats['input']) == set(DATASETS),
            f'Paired statistics producer differs from receipt: {stage}')

    def profile_table(stem):
        return signed_csv(root / (stem + '.csv'), design['tables'][stem])

    def paired_table(key):
        return signed_csv(root / key, stats['tables'][key])

    cases, alias_rows, columns = (profile_table(stem) for stem in ('cases', 'aliases', 'columns'))
    overview = paired_table('overview.csv')
    ids = [row['case'] for row in cases]
    names = [row['arm'] for row in columns]
    require(len(ids) == len(set(ids)) == len(overview) == stats['cases'] == expected
            and len(names) == len(set(names)) == stats['columns']
            and [int(row['col']) for row in columns] == list(range(len(columns)))
            and [row['case'] for row in alias_rows] == ids
            and [row['case'] for row in overview] == ids
            and all(all(row[k] == value for k, value in case.items())
                    for row, case in zip(overview, cases, strict=True)),
            f'Case or arm identity differs between receipts: {stage}')
    require(len(names) >= 24 and names[:24] == stats['channels'][:24]
            and stats['channels'][24:] == [*ROLES[1:], 'best21', 'best24'],
            f'Baseline order differs between receipts: {stage}')
    aliases = {row['case']: {role: int(row[role]) for role in ROLES} for row in alias_rows}
    require(all(0 <= col < len(names) or (role == 'Bm' and col == -1)
                for armset in aliases.values() for role, col in armset.items()), 'Invalid arm index')
    quality = {d: paired_table(f'{d}/quality.csv') for d in DATASETS}
    for d, rows in quality.items():
        require([row['arm'] for row in rows] == names, f'Quality arm order: {stage}/{d}')
    for row in overview:
        slots = aliases[row['case']]
        for role in ('W', 'W2B'):
            arm_rows = [quality[d][slots[role]] for d in DATASETS]
            require(all(flag(row, role + '_' + key) == all(flag(arm, key) for arm in arm_rows)
                        for key in ('raw', 'full')), f'Original pass flags: {row["case"]}/{role}')
        require(all(int(row[d + '_best24']) == int(quality[d][slots['W']]['best24'])
                    for d in DATASETS), f'W pass count: {row["case"]}')
    return Replay(overview, aliases, quality,
                  dict(stage=stage, profile_receipt=sha(profile_bytes), paired_receipt=sha(stats_bytes)))


def flag(row, key):
    value = row[key]
    require(value in ('0', '1'), f'Invalid decision flag: {key}={value}')
    return value == '1'


def configure():
    mpl.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK,
        'mathtext.fontset': 'dejavusans', 'axes.labelcolor': MUTED,
        'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.titlecolor': INK,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.spines.left': False, 'axes.spines.bottom': False,
        'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0,
        'grid.color': GRID, 'grid.linewidth': .75, 'figure.facecolor': 'white',
        'svg.fonttype': 'path', 'svg.hashsalt': 'e006-p29-three-actions',
    })


def heading(fig, kicker, title, deck):
    fig.text(.046, .965, kicker, color=TEAL, fontsize=10, weight='bold')
    fig.text(.046, .924, title, fontsize=22, weight='bold')
    fig.text(.046, .894, deck, color=MUTED, fontsize=10.5)


def percentage(count):
    require(0 <= count <= REPS, 'Invalid paired draw count')
    return 100 * count / REPS


def threshold_panels(route, draws, rows, midpoint, dashes):
    thresholds = [float(row['t']) for row in rows]
    require(all(isfinite(x) for x in thresholds) and len(set(thresholds)) == len(rows),
            'Distinct finite witness thresholds')
    lo, hi = (float(midpoint[k]) for k in ('left', 'right'))
    padding = .035 * (thresholds[-1] - thresholds[0])
    limits = thresholds[0] - padding, thresholds[-1] + padding
    require(limits[0] < lo < float(midpoint['t']) < hi < limits[1], 'Witness segment bounds')
    mid_index = rows.index(midpoint)
    for ax in (route, draws):
        ax.axvspan(lo, hi, fc=PALE_TEAL, lw=0)
        ax.set(xlim=limits, ylim=(-3, 103), yticks=(0, 25, 50, 75, 100))
        ax.tick_params(axis='both', labelsize=9, pad=4)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis='y')
    for row in rows:
        n, u, b = (int(row[k]) for k in ('H', 'U', 'B'))
        require(n > 0 and u >= 0 and b >= 0 and u + b == n
                and flag(row, 'interior') == (20 * min(u, b) >= n), 'Branch coverage')
    share = np.array([100 * int(row['U']) / int(row['H']) for row in rows])
    route.axhspan(-3, 5, fc=PALE_RED, lw=0)
    route.axhspan(95, 103, fc=PALE_RED, lw=0)
    route.plot(thresholds, share, color=INK, marker='o', ms=4, lw=1.65, zorder=2.5)
    route.scatter(thresholds[mid_index], share[mid_index], c=INK, marker='D', s=55,
                  edgecolors='white', linewidths=1, zorder=4)
    route.tick_params(labelbottom=False)
    route.set_ylabel('H routed to U')
    draws.axhline(50, color=MUTED, lw=.85, linestyle='--', zorder=1.5)
    for d, ls in zip(DATASETS, dashes, strict=True):
        values = [percentage(int(row[d + '_best24'])) for row in rows]
        color = DATASET_COLORS[d]
        draws.plot(thresholds, values, label=d, color=color, linestyle=ls,
                   marker='o', ms=4.2, lw=1.75)
        draws.scatter(thresholds[mid_index], values[mid_index], c=color, marker='D', s=55,
                      edgecolors='white', linewidths=1, zorder=4)
    draws.xaxis.set_major_locator(MaxNLocator(nbins=5))
    draws.set_xlabel('Concentration threshold')
    draws.set_ylabel('W draws beating all 24')


def dose_matrix(ax, rows, midpoint, left_column):
    xs = np.arange(len(rows))
    ys = np.arange(len(DOSE_FLAGS))
    ax.set(xlim=(-.52, len(rows) - .48), ylim=(len(ys) - .46, -.54))
    ax.set_yticks(ys, [label for label, _ in DOSE_FLAGS] if left_column else [])
    labels = [f'{float(row["t"]):.{8 if row is midpoint else 5}f}'.rstrip('0') for row in rows]
    ax.set_xticks(xs, labels, rotation=36, ha='right', rotation_mode='anchor')
    ax.tick_params(axis='both', labelsize=9, pad=4)
    mid_index = rows.index(midpoint)
    ax.axvspan(mid_index - .43, mid_index + .43, color=PALE_TEAL, lw=0)
    for y in (2.5, 6.5):
        ax.axhline(y, color=GRID, lw=.9)
    for y, (_, key) in enumerate(DOSE_FLAGS):
        values = [
            all(flag(row, 'beat_' + role) for role in ('L', 'U', 'B')) if key == 'static'
            else flag(row, key) for row in rows
        ]
        passed = np.array(values, dtype=bool)
        ax.scatter(xs[passed], np.full(passed.sum(), y), marker='o', s=27, c=TEAL,
                   linewidths=0, zorder=3)
        ax.scatter(xs[~passed], np.full((~passed).sum(), y), marker='x', s=23, c=ORANGE,
                   linewidths=1.2, zorder=3)


DOSE_TITLE = 'Two threshold intervals and their neighboring checks'


def dose_figure(replay):
    fig = plt.figure(figsize=(14.5, 10.7))
    heading(fig, 'E006  /  P29  /  FIRST REPLAY', DOSE_TITLE,
            'Three-action rule W with U on the diffuse side of H  ·  12 checks per witness')
    dashes = ('-', '--', '-.')
    legend = [Line2D([], [], color=DATASET_COLORS[d], lw=1.7, ls=ls, marker='o', ms=4, label=d)
              for d, ls in zip(DATASETS, dashes, strict=True)]
    legend += [Patch(fc=PALE_TEAL, label='Selected interval'),
               Line2D([], [], color=INK, ls='', marker='D', ms=5, label='Interval midpoint'),
               Patch(fc=PALE_RED, label='One H side below 5%')]
    fig.legend(handles=legend, loc='center left', bbox_to_anchor=(.04, .858),
               ncol=6, frameon=False, fontsize=10, columnspacing=1.55, handlelength=1.7)
    upper = fig.add_gridspec(2, 2, left=.155, right=.973, top=.778, bottom=.487,
                             wspace=.24, hspace=.11, height_ratios=(.71, 1))
    lower = fig.add_gridspec(1, 2, left=.155, right=.973, top=.376, bottom=.139, wspace=.24)
    fig.text(.046, .419, 'Original-score checks', fontsize=12, weight='bold')
    fig.text(.046, .397, 'The grid spaces the evaluated thresholds evenly. Each win requires all three datasets.',
             color=MUTED, fontsize=9.5)
    fig.legend(handles=[Line2D([], [], marker='o', ms=5, ls='', color=TEAL, label='Pass'),
                        Line2D([], [], marker='x', ms=6, ls='', color=ORANGE, label='Fail')],
               loc='center right', bbox_to_anchor=(.977, .413), ncol=2, frameon=False,
               fontsize=9.5, handletextpad=.35, columnspacing=.65)
    witnesses = (('H04-CP48', 'TR05968', 'inside_all', 'Beats G$_U$, G$_B$ and W2'),
                 ('H03-CP30', 'TR01693', 'inside_drop_U_W2', 'Deletion margins with wins over G$_U$ and W2'))
    for j, (cell, trial, scope, subtitle) in enumerate(witnesses):
        rows = sorted((row for row in replay.overview if row['cell'] == cell), key=lambda r: float(r['t']))
        midpoints = [row for row in rows if row['scope'] == scope]
        require(len(rows) == 12 and len(midpoints) == 1
                and all(row['trial'] == trial and row['side'] == 'diffuse' for row in rows)
                and sum(row['scope'] == 'grid' for row in rows) == 11, f'Witness coverage: {cell}')
        midpoint, = midpoints
        route = fig.add_subplot(upper[0, j])
        draws = fig.add_subplot(upper[1, j], sharex=route)
        pos = route.get_position()
        fig.text(pos.x0, .817, f'{cell}  ·  {trial}', fontsize=12, weight='bold')
        fig.text(pos.x0, .794, subtitle, fontsize=9.7, color=MUTED)
        threshold_panels(route, draws, rows, midpoint, dashes)
        dose_matrix(fig.add_subplot(lower[0, j]), rows, midpoint, j == 0)
    fig.text(.046, .063, 'U share pools calibration and test images across datasets within H. '
             'B receives the rest of H. Curves connect evaluated points.', fontsize=9.4, color=MUTED)
    fig.text(.046, .043, f'Each draw recalibrates the rule. Rates are per dataset over {REPS:,} paired draws. '
             'The lower grid uses the original sample.', fontsize=9.4, color=MUTED)
    fig.text(.046, .023, 'G$_U$ / G$_B$ use one action inside H. W2 replaces B with L. '
             'W2B replaces U with L. Bm shifts the L scores using normal means.',
             fontsize=9.4, color=MUTED)
    return fig


def comparison(replay, d):
    # The best-24 envelope takes the best component separately on the original sample.
    key, scale = ('ap', 100) if d == 'KSDD2' else ('micro_tp', 1)
    rows = replay.quality[d]
    baseline = max(float(row[key]) for row in rows[:24])
    table = {}
    for case, slots in replay.aliases.items():
        table[case] = {}
        for role in ('W', 'W2B'):
            row = rows[slots[role]]
            gain = scale * (float(row[key]) - baseline)
            require(isfinite(gain), f'Non-finite original gain: {case}/{d}/{role}')
            table[case][role] = percentage(int(row['best24'])), gain, flag(row, 'raw')
    return table


COMPLETE_TITLE = 'Original gains and resampling stability across the completed replay'


def complete_figure(replay):
    scopes = {scope: [row for row in replay.overview if row['scope'] == scope] for scope, _ in SCOPES}
    require(all(scopes.values()) and sum(map(len, scopes.values())) == len(replay.overview)
            and all(flag(row, row['scope']) for row in replay.overview), 'Complete replay scope coverage')
    fig = plt.figure(figsize=(14.8, 10.25))
    heading(fig, 'E006  /  P29  /  COMPLETE REPLAY', COMPLETE_TITLE,
            f'{len(replay.overview)} labelled interval midpoints  ·  W and W2B evaluated on the same '
            f'{REPS:,} paired draws')
    styles = (('W', TEAL, 'o'), ('W2B', ORANGE, '^'))
    legend = [Line2D([], [], color=color, ls='', marker=marker, ms=6, label=role)
              for role, color, marker in styles]
    legend += [Line2D([], [], color=MUTED, ls='', marker='o', ms=6, mfc='none',
                      label='Misses original-sample comparator'),
               Line2D([], [], color=INK, lw=1.6, marker='D', ms=5, label='Coordinate medians')]
    fig.legend(handles=legend, loc='center left', bbox_to_anchor=(.04, .854), frameon=False,
               fontsize=10, ncol=4, columnspacing=1.45, handlelength=1.6)
    grid = fig.add_gridspec(3, 3, left=.216, right=.973, top=.769, bottom=.159, hspace=.25, wspace=.22)

    for j, d in enumerate(DATASETS):
        table = comparison(replay, d)
        values = [point[1] for pair in table.values() for point in pair.values()]
        low, high = min(0, min(values)), max(0, max(values))
        pad = (high - low) * .075
        require(pad > 0, f'Original gains have no variation: {d}')
        for i, (scope, label) in enumerate(SCOPES):
            rows = scopes[scope]
            ax = fig.add_subplot(grid[i, j])
            ax.set(xlim=(-4, 104), ylim=(low - pad, high + pad), xticks=(0, 25, 50, 75, 100))
            ax.tick_params(axis='both', labelsize=9, pad=5, labelbottom=i == len(SCOPES) - 1)
            ax.grid()
            ax.axvline(50, color=MUTED, lw=.85, linestyle='--', zorder=1.5)
            ax.axhline(0, color=MUTED, lw=.8, zorder=1.5)
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=d != 'KSDD2'))
            if i == 0:
                metric = 'AP change (percentage points)' if d == 'KSDD2' else 'Change in micro-defect detections'
                ax.set_title(f'{d}\n{metric}', loc='left', fontsize=11.3, weight='bold', pad=10)
            if j == 0:
                center = (ax.get_position().y0 + ax.get_position().y1) / 2
                fig.text(.046, center + .016, label, fontsize=11, weight='bold', va='center')
                fig.text(.046, center - .031, f'{len(rows)} midpoint' + ('s' if len(rows) != 1 else ''),
                         fontsize=9.6, color=MUTED, va='center')
            medians = []
            alpha = .76 if len(rows) < 5 else .38
            for role, color, marker in styles:
                a = np.array([table[row['case']][role] for row in rows])
                ok = a[:, 2].astype(bool)
                ax.scatter(a[ok, 0], a[ok, 1], marker=marker, color=color, s=30, alpha=alpha,
                           linewidths=0, zorder=3)
                ax.scatter(a[~ok, 0], a[~ok, 1], marker=marker, facecolors='none', edgecolors=color,
                           s=32, alpha=alpha, linewidths=.95, zorder=3)
                medians.append(np.median(a[:, :2], axis=0))
            # The singleton panel uses its actual pair. Other panels join the two series medians.
            ax.plot(*np.array(medians).T, color=INK, lw=1.15, alpha=.7, zorder=2.5)
            if len(rows) > 1:
                for (x, y), (_, color, _) in zip(medians, styles, strict=True):
                    ax.scatter(x, y, marker='D', s=43, c=color, edgecolors='white',
                               linewidths=.9, zorder=4)
    fig.text(.216, .107, 'Paired draws beating all 24 baselines', fontsize=10.5, color=MUTED)
    fig.text(.046, .065, 'Original gain uses the strongest baseline for the plotted metric. '
             'The VisA and MVTec comparator also requires no more false alarms and no AUROC loss.',
             fontsize=9.4, color=MUTED)
    fig.text(.046, .043, 'W2B sends U to L. The three simpler rules are G$_U$, G$_B$ and W2. '
             'Deletion margins require at least 2 more detections and 1 fewer false alarm.',
             fontsize=9.4, color=MUTED)
    fig.text(.046, .021, 'The sweep selected these midpoints on the original images. '
             'Intervals and arms reuse images, scores and draws, so the points are dependent.',
             fontsize=9.4, color=MUTED)
    return fig


def svg_bytes(fig, title, replay):
    buffer = BytesIO()
    fig.savefig(buffer, format='svg', metadata={
        'Date': None, 'Title': title, 'Creator': 'VTC Research / E006',
        'Description': json.dumps(replay.provenance, sort_keys=True),
    })
    return buffer.getvalue()


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preview', action='store_true', help='write scratch SVG and PNG previews')
    mode.add_argument('--verify', action='store_true', help='compare the saved SVGs byte for byte')
    args = parser.parse_args()
    run_root = Path(os.environ['R']).resolve()
    require(Path(os.environ['E6']).resolve() == HERE.parents[1] and
            run_root == HERE.parents[6] / '.tmp/e006', 'Source runtime.sh from the E006 worktree')
    receipts = run_root / 'extension/three_actions'
    figures = [('threshold_replay', DOSE_TITLE, dose_figure, accepted_replay(receipts, 'first', 24))]
    if args.preview and not (receipts / 'paired-complete/accepted.json').is_file():
        print('Complete paired statistics receipt pending. Rendering the first replay preview.', flush=True)
    else:
        figures.append(('complete_replay', COMPLETE_TITLE, complete_figure,
                        accepted_replay(receipts, 'complete', 183)))
    configure()
    target = run_root / 'tmp/tri_chart' if args.preview else OUT
    if args.preview:
        target.mkdir(parents=True, exist_ok=True)
    for name, title, plot, replay in figures:
        fig = plot(replay)
        svg = svg_bytes(fig, title, replay)
        path = target / (name + '.svg')
        record = dict(path=str(path), bytes=len(svg), sha256=sha(svg))
        if args.preview:
            path.write_bytes(svg)
            png = target / (name + '.png')
            fig.savefig(png, dpi=130)
            record['png_sha256'] = sha(png.read_bytes())
        elif args.verify or path.exists():
            require(path.is_file() and path.read_bytes() == svg, f'Missing or changed figure: {path}')
        else:
            with path.open('xb') as fp:
                fp.write(svg)
        plt.close(fig)
        print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()

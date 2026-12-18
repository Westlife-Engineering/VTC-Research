"""P28c risk-matched reassignment and ranking contributions from signed tables."""

from argparse import ArgumentParser
from csv import DictReader
from io import BytesIO, StringIO
from itertools import product
from math import isclose, isfinite
from pathlib import Path

from common6 import DS, R, digest, load, require, sha
import plots6 as style
from plots6 import Line2D, plt

OUT = Path(__file__).resolve().parent / 'results'
RECEIPTS = R / 'extension/tail_reassignment'
PREVIEW = R / 'tmp/ta_chart'
TITLE = 'Risk-matched reassignment and ranking gains'
LEVELS = ('1', '2', '4', '8', '16', '0')
LEVEL_LABELS = (*LEVELS[:-1], 'Adjacent pairs')
SPLITS = ('cal', 'test')
WITNESS = 'CQ01855'
SEGMENTS, DRAWS, STATES = 13, 511, 638
OUTCOMES = ('full', 'gain', 'full_gain')
OUTCOME_LABELS = ('Pass full criteria', 'Improve over G', 'Both')
ROUTE_LABELS = ('Could change', 'Changed (draw mean)')
ROUTE_COLORS = ('#b4cada', style.BLUE)
RANKS = (('VisA', 'auc', 'AUROC'), ('MVTec', 'auc', 'AUROC'), ('KSDD2', 'ap', 'AP'))
STRATA = ('normal', 'micro', 'other')
RANK_LABELS = ('Normal', 'Micro anomaly', 'Other anomaly', 'Net W − G')
RANK_COLORS = (style.TEAL, style.INDIGO, style.ORANGE, style.INK)


def signed_rows(group, name, receipt):
    path = OUT / group / f'{name}.csv'
    raw = path.read_bytes()
    require(len(raw) == receipt['bytes'] and sha(raw) == receipt['sha256'], f'signed {path}')
    rows = list(DictReader(StringIO(raw.decode('utf-8'), newline='')))
    require(len(rows) == receipt['rows'], f'row count {path}')
    return rows


def index_rows(rows, fields, expected, label):
    by_key = {tuple(row[field] for field in fields): row for row in rows}
    require(len(by_key) == len(rows) and by_key.keys() == set(expected), f'{label} coverage')
    return by_key


def read_matches(cases):
    tables = load(RECEIPTS / 'match/accepted.json')['tables']
    comparison_rows = signed_rows('match', 'comparisons', tables['comparisons'])
    routes = signed_rows('match', 'routes', tables['routes'])
    comparisons = index_rows(
        [row for row in comparison_rows if (row['dataset'], row['role']) == ('joint', 'W')],
        ('level', 'case'), product(LEVELS, (*cases, WITNESS)), 'joint W')
    by_route = index_rows(routes, ('level', 'case', 'dataset', 'split'),
                          product(LEVELS, (*cases, WITNESS), DS, SPLITS), 'routes')

    outcomes, mobility, h_counts = [], [], []
    for level in LEVELS:
        totals = [0, 0, 0]
        for case in cases:
            row = comparisons[level, case]
            full, gain, both = counts = tuple(int(row[key]) for key in OUTCOMES)
            require(int(row['draws']) == DRAWS and all(int(row[f'{key}_signed']) == 1 for key in OUTCOMES)
                    and 0 <= full <= DRAWS and 0 <= gain <= DRAWS
                    and max(0, full + gain - DRAWS) <= both <= min(full, gain),
                    f'joint W draw counts {case} {level}')
            totals = [total + count for total, count in zip(totals, counts, strict=True)]
        outcomes.append(totals)

        total_h, eligible, changed = 0, 0, 0.
        for case, dataset, split in product(cases, DS, SPLITS):
            row = by_route[level, case, dataset, split]
            h, movable = (int(row[key]) for key in ('H', 'movable'))
            changed_mean = float(row['changed_mean'])
            require(0 <= changed_mean <= movable <= h and float(row['changed_actual']) == 0
                    and h == int(by_route['1', case, dataset, split]['H']),
                    f'route counts {case} {level} {dataset} {split}')
            total_h += h
            eligible += movable
            changed += changed_mean
        h_counts.append(total_h)
        require(total_h > 0, f'H denominator {level}')
        mobility.append((100 * eligible / total_h, 100 * changed / total_h))
    return outcomes, mobility, h_counts[0]


def read_ranks():
    receipt = load(RECEIPTS / 'breakdown/accepted.json')
    signature = receipt.pop('sha256')
    require(signature == digest(receipt) and not receipt['smoke'] and receipt['distinct_states'] == STATES
            and receipt['cases']['ALL'] == STATES and receipt['cases'][WITNESS] == 1
            and receipt['witness'].startswith(f'{WITNESS}-')
            and receipt['axes']['rank_delta_units'] == 'score fraction', 'signed breakdown scope')
    cases = tuple(sorted(set(receipt['cases']) - {'ALL', WITNESS}))
    require(len(cases) == SEGMENTS and sum(receipt['cases'][case] for case in cases) == STATES,
            'distinct subsegment states')
    rows = signed_rows('breakdown', 'ranks', receipt['tables']['ranks'])
    metrics = {(dataset, key) for dataset, key, _ in RANKS}
    selected = [row for row in rows if row['case'] == row['product'] == 'ALL'
                and (row['dataset'], row['metric']) in metrics]
    by_rank = index_rows(selected, ('dataset', 'metric', 'stratum'),
                         ((*metric, stratum) for metric in metrics for stratum in STRATA),
                         'rank contributions')
    ranks = []
    for dataset, key, _ in RANKS:
        values = [by_rank[dataset, key, stratum] for stratum in STRATA]
        contributions = [float(row['contribution_mean']) for row in values]
        totals = {float(row['total_delta_mean']) for row in values}
        require(all(int(row['states']) == STATES for row in values) and len(totals) == 1
                and all(isfinite(value) for value in contributions), f'{dataset} rank means')
        total, = totals
        require(isclose(sum(contributions), total, rel_tol=0, abs_tol=1e-12), f'{dataset} rank sum')
        ranks.append([100 * value for value in (*contributions, total)])
    return cases, ranks


def outcome_table(ax, outcomes):
    centers = (1.98, 3.04, 4.07)
    ax.set(xlim=(0, 4.65), ylim=(5.5, -.5), xticks=[], yticks=[])
    for xpos, label in zip(centers, OUTCOME_LABELS, strict=True):
        ax.text(xpos, -.78, label, ha='center', va='bottom', fontsize=9.4, weight='bold')
    ax.text(.09, -.78, 'Risk match', va='bottom', fontsize=9.4, weight='bold')
    for ypos, (label, counts) in enumerate(zip(LEVEL_LABELS, outcomes, strict=True)):
        if ypos % 2 == 1:
            ax.axhspan(ypos - .5, ypos + .5, color=style.LIGHT, zorder=0)
        ax.text(.09, ypos, label, fontsize=9.7, va='center')
        for xpos, count in zip(centers, counts, strict=True):
            ax.text(xpos, ypos, f'{count:,}', ha='center', va='center', fontsize=10,
                    color=style.INDIGO if xpos == centers[-1] else style.INK,
                    weight='bold' if xpos == centers[-1] else 'normal')
    ax.axhline(-.5, color=style.GRIDLINE, lw=.8)


def route_shares(ax, shares):
    for ypos in range(1, len(LEVELS), 2):
        ax.axhspan(ypos - .5, ypos + .5, color=style.LIGHT, zorder=0)
    for j, (label, color) in enumerate(zip(ROUTE_LABELS, ROUTE_COLORS, strict=True)):
        yy = [i + (-.17, .17)[j] for i in range(len(LEVELS))]
        values = [row[j] for row in shares]
        ax.barh(yy, values, height=.28, color=color, label=label, zorder=3)
        for y, value in zip(yy, values, strict=True):
            ax.annotate(f'{value:.1f}%', (value, y), xytext=(4, 0), textcoords='offset points',
                        va='center', color=style.INK, fontsize=8.3)
    ax.set(xlim=(0, 87), ylim=(5.5, -.5), yticks=[])
    ax.set_xticks((0, 20, 40, 60, 80), ('0%', '20%', '40%', '60%', '80%'))
    ax.tick_params(axis='x', labelsize=9, pad=5)
    ax.grid(axis='x')
    ax.legend(loc='lower left', bbox_to_anchor=(-.016, 1.021), ncol=2, frameon=False,
              columnspacing=1.5, handlelength=1.2, handletextpad=.5, fontsize=9.2)


def rank_panel(ax, dataset, metric, values, label_rows):
    ax.set_title(f'{dataset}  ·  {metric}', fontsize=10.5, weight='bold', pad=8)
    ax.set(xlim=(-.95, 2.38), ylim=(3.56, -.54))
    ax.set_yticks(range(len(RANK_LABELS)), RANK_LABELS if label_rows else [''] * len(RANK_LABELS))
    ax.set_xticks((-.5, 0, .5, 1, 1.5, 2), ('−0.5', '0', '0.5', '1.0', '1.5', '2.0'))
    ax.tick_params(axis='both', labelsize=9, pad=6)
    ax.grid(axis='x')
    ax.axhline(2.5, color=style.GRIDLINE, lw=.8, zorder=2)
    ax.axvline(0, color=style.MUTE, lw=.8, zorder=2)
    for y, (value, color) in enumerate(zip(values, RANK_COLORS, strict=True)):
        ax.hlines(y, 0, value, lw=2.2, color=color, zorder=3)
        ax.plot(value, y, 'D' if y == 3 else 'o', color=color, markersize=4.5, zorder=4)
        direction = -1 if value < 0 else 1
        label = f'{value:+.3f}'.replace('-', '−') if value else '0.000'
        ax.annotate(label, (value, y), xytext=(5 * direction, 0), textcoords='offset points',
                    ha='left' if direction > 0 else 'right', va='center',
                    color=color, fontsize=8.6, weight='bold' if y == 3 else 'normal')


def make_figure(outcomes, shares, total_h, ranks):
    fig = plt.figure(figsize=(11.9, 8.6))
    left = .048
    style.heading(fig, TITLE, 'E006  /  P28c', width=left)
    fig.text(left, .859, 'A   Frequency-preserving random reassignment', fontsize=12, weight='bold')
    fig.text(left, .828, f'{SEGMENTS} subsegment midpoints × {DRAWS} draws per setting  ·  '
             'additional witness excluded', color=style.MUTE, fontsize=9.7)
    fig.text(left, .789, f'W outcomes across all three datasets  /  counts out of {SEGMENTS * DRAWS:,}',
             fontsize=10.4, weight='bold')
    fig.text(.545, .789, f'Share of H images  /  {total_h:,} per setting',
             fontsize=10.4, weight='bold')

    outcome_table(fig.add_axes([left, .510, .463, .240]), outcomes)
    route_shares(fig.add_axes([.545, .510, .407, .240]), shares)
    fig.text(left, .457, 'W is the concentration rule and G is the original gate. '
             'H pools high-risk images across datasets, splits and subsegments.', color=style.MUTE, fontsize=9)
    fig.add_artist(Line2D([left, .952], [.429, .429], transform=fig.transFigure,
                          lw=.8, color=style.GRIDLINE))

    fig.text(left, .390, 'B   Test-image contributions to ranking gains', fontsize=12, weight='bold')
    fig.text(left, .356, f'Mean across {STATES} distinct states  ·  W versus G in percentage points',
             color=style.MUTE, fontsize=9.7)
    for i, ((dataset, _, metric), values) in enumerate(zip(RANKS, ranks, strict=True)):
        ax = fig.add_axes([.157 + .27 * i, .104, .248, .185])
        rank_panel(ax, dataset, metric, values, i == 0)
    fig.text(left, .037, 'Contributions average the marginal changes from switching each test-image class '
             'from G to W over all six class orderings.', color=style.MUTE, fontsize=9)
    return fig


def render(fig, verify, preview):
    stream = BytesIO()
    fig.savefig(stream, format='svg', metadata={'Date': None, 'Title': f'P28c | {TITLE}',
                                               'Creator': 'VTC Research / E006'})
    svg = stream.getvalue()
    if preview:
        PREVIEW.mkdir(parents=True, exist_ok=True)
        path = PREVIEW / 'response.svg'
        path.write_bytes(svg)
        fig.savefig(PREVIEW / 'response.png', dpi=130)
    else:
        path = OUT / 'response.svg'
        if verify or path.exists():
            require(path.is_file() and path.read_bytes() == svg, f'missing or changed figure: {path}')
        else:
            with path.open('xb') as target:
                target.write(svg)
    plt.close(fig)
    return dict(path=str(path), sha256=sha(svg), bytes=len(svg))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--preview', action='store_true', help='render SVG and PNG in run scratch')
    mode.add_argument('--verify', action='store_true', help='compare the saved SVG to a fresh render byte for byte')
    args = cli.parse_args()
    style.configure()
    cases, ranks = read_ranks()
    print(render(make_figure(*read_matches(cases), ranks), args.verify, args.preview))

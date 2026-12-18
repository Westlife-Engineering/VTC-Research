"""Render the signed P25 assessment exports as deterministic test-set SVGs.

Source E006 runtime.sh, prepend "$R/expert/isolated:$E6/extension" to
PYTHONPATH, then run "$PY" -B -m extension.residual_scale.rs_curves.
"""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
from math import isclose, isfinite
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from extension import design
from extension.gpu_reports import export_assess as exports
from extension.residual_scale.rs_effects import (
    ALARMS, AP, CELL, ENDPOINTS, INVENTORY, LEVELS, SELECTOR, SPECS, TRANSITIONS, ZERO, comparisons,
)


OUT = Path(__file__).resolve().parent / 'results' / 'curves'
STAGE = 'P25'
TABLES = ('quality', 'paired', 'transfers')
METRICS = ('micro_tp', 'fp', 'tp', 'auroc', 'ap', 'micro_at_05')
COUNT_COHORT = {'micro_tp': 'micro', 'fp': 'normal', 'tp': 'positive'}
IMAGES = {'VisA': 2162, 'MVTec': 1725, 'KSDD2': 1004}
DATASET_LABELS = {'VisA': 'VisA', 'MVTec': 'MVTec AD', 'KSDD2': 'KSDD2'}
FAMILIES = comparisons()
PATHS = {state: (ZERO, *(CELL[(lam, *state)] for lam in LEVELS)) for state in design.STATES}
PREVIOUS = {a: b for path in PATHS.values() for b, a in zip(path, path[1:])}
STYLES = {
    ('off', 'base'): ('Suppression off', '#34435b', '-'),
    ('fixed', 'base'): ('Fixed 0.1 · native coverage', '#007d73', '-'),
    ('linear', 'base'): ('Linear to 0.2 · native coverage', '#ab4c17', '-'),
    ('fixed', 'rank'): ('Fixed 0.1 · residual rank', '#3b5bb4', (0, (4, 2))),
    ('linear', 'rank'): ('Linear to 0.2 · residual rank', '#9a3774', (0, (4, 2))),
}
TICKS = (1/256, 1/16, 1/4, 1, 2, 4, 8, 16, 128, 1024, 16384)
TICK_LABELS = ('1/256', '1/16', '1/4', '1', '2', '4', '8', '16', '128', '1,024', '16,384')
INK, MUTED, GRID = '#132d42', '#4b6072', '#e1e7ee'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(rows, *fields):
    index = {tuple(row[field] for field in fields): row for row in rows}
    require(len(index) == len(rows), f'duplicate P25 rows for {fields}')
    return index


def number(row, field):
    value = float(row[field])
    require(isfinite(value), f'nonfinite P25 value for {field}: {row}')
    return value


def count(row, field):
    value = number(row, field)
    require(value.is_integer() and value >= 0, f'invalid P25 count for {field}: {row}')
    return int(value)


def close(a, b):
    return isclose(a, b, rel_tol=0, abs_tol=1.e-12)


def validate_quality(ds, rows):
    quality = {arm: row for (arm,), row in indexed(rows, 'arm').items()}
    require(len(quality) == 302 and {AP, *ENDPOINTS} <= quality.keys(), 'incomplete P25 quality inventory')
    cohort = {key: count(quality[AP], key) for key in ('normal', 'positive', 'micro')}
    require(cohort['normal'] + cohort['positive'] == IMAGES[ds]
            and min(cohort['normal'], cohort['positive']) > 0 and cohort['micro'] <= cohort['positive'],
            f'P25 test cohort mismatch: {ds}')
    for arm, row in quality.items():
        require(row['category'] == 'ALL' and all(count(row, key) == n for key, n in cohort.items()),
                f'P25 quality denominator mismatch: {ds}, {arm}')
        for metric in METRICS:
            value = number(row, metric)
            require(0 <= value <= 1 if metric not in COUNT_COHORT else
                    value.is_integer() and 0 <= value <= cohort[COUNT_COHORT[metric]],
                    f'invalid P25 metric {metric}: {ds}, {arm}')
        if arm in SPECS:
            spec = SPECS[arm]
            role = 'p25_new' if arm in INVENTORY['arms'] else 'p25_witness'
            require(number(row, 'lam') == spec['lam'] and row['b'] == spec['b']
                    and row['c'] == spec['c'] and row['role'] == role,
                    f'P25 endpoint specification mismatch: {ds}, {arm}')
        else:
            require(all(row[key] == '' for key in ('lam', 'b', 'c'))
                    and row['role'] not in ('p25_new', 'p25_witness'),
                    f'unexpected P25 endpoint in quality: {ds}, {arm}')
    return quality, cohort


def verify_pairs(data, quality, cohort):
    pairs = indexed(data['paired'], 'group', 'arm', 'reference', 'metric')
    transfers = indexed(data['transfers'], 'group', 'arm', 'reference')
    inventory = {(group, a, b) for group, edges in FAMILIES.items() for a, b in edges}
    require(transfers.keys() == inventory and pairs.keys() == {(*key, m) for key in inventory for m in METRICS},
            'incomplete P25 paired or transfer inventory')
    texture_n = count(next(iter(transfers.values())), 'high_texture_fp_n')
    require(texture_n <= cohort['normal'], 'invalid P25 high-texture normal denominator')
    n_images = cohort['positive'] + cohort['normal']
    radii = {}
    for (group, arm, ref), transfer in transfers.items():
        lhs, rhs = quality[arm], quality[ref]
        require(transfer['category'] == 'ALL' and count(transfer, 'images') == n_images
                and count(transfer, 'score_changed') <= n_images,
                f'P25 transfer image count mismatch: {arm} vs {ref}')
        for metric in ALARMS:
            denominator = cohort[COUNT_COHORT[metric]] if metric in COUNT_COHORT else texture_n
            plus, minus, both, neither = (count(transfer, f'{metric}_{side}') for side in TRANSITIONS)
            require(denominator == count(transfer, f'{metric}_n') == plus + minus + both + neither
                    and plus + both == number(lhs, metric) and minus + both == number(rhs, metric),
                    f'P25 alarm transfers disagree with quality: {arm} vs {ref}, {metric}')
        if group == 'adjacent':
            reverse = transfers[group, ref, arm]
            require(transfer['score_changed'] == reverse['score_changed'],
                    f'P25 adjacent score changes disagree: {arm} vs {ref}')
        for metric in METRICS:
            row = pairs[group, arm, ref, metric]
            delta, low, high, radius, joint_low, joint_high = (
                number(row, field) for field in ('delta', 'low', 'high', 'radius', 'joint_low', 'joint_high'))
            require(close(delta, number(lhs, metric) - number(rhs, metric)) and low <= high and radius >= 0
                    and close(joint_low, delta - radius) and close(joint_high, delta + radius)
                    and radius == radii.setdefault((group, metric), radius)
                    and count(row, 'valid') == count(row, 'joint_valid') == 2000
                    and count(row, 'family') == len(FAMILIES[group]),
                    f'P25 paired interval mismatch: {group}, {arm} vs {ref}, {metric}')
    return pairs, transfers


def collect(ds, loader=exports.read):
    data = {name: loader(STAGE, ds, name) for name in TABLES}
    require(all(rows and all(row['dataset'] == ds for row in rows) for rows in data.values()),
            f'P25 source dataset mismatch: {ds}')
    quality, cohort = validate_quality(ds, data['quality'])
    pairs, transfers = verify_pairs(data, quality, cohort)
    points, intervals = {}, []
    for arm in (AP, ZERO, *(a for path in PATHS.values() for a in path[1:])):
        row = quality[arm]
        point = dict(dataset=ds, arm=arm, role=row['role'], lam=row['lam'], b=row['b'], c=row['c'],
                     input_cells=SELECTOR.CELLS, retained_cells=SELECTOR.BUDGET, **cohort,
                     **{metric: number(row, metric) for metric in (*METRICS, 'high_texture_fp')})
        if arm != AP:
            transfer = transfers[AP, arm, AP]
            n = count(transfer, 'images')
            point.update(score_changed_AP192=count(transfer, 'score_changed'),
                         score_changed_AP192_fraction=count(transfer, 'score_changed') / n)
            for metric in ALARMS:
                for field in ('n', *TRANSITIONS):
                    point[f'{metric}_{field}_vs_AP192'] = count(transfer, f'{metric}_{field}')
            intervals.extend(pairs[AP, arm, AP, metric] for metric in METRICS)
        if arm in PREVIOUS:
            ref = PREVIOUS[arm]
            prior = transfers['adjacent', arm, ref]
            point.update(previous_arm=ref, previous_lam=SPECS[ref]['lam'],
                         previous_same_state=int(SPECS[arm]['b'] == SPECS[ref]['b']
                                                 and SPECS[arm]['c'] == SPECS[ref]['c']),
                         score_changed_previous=count(prior, 'score_changed'),
                         score_changed_previous_fraction=count(prior, 'score_changed') / count(prior, 'images'))
        points[arm] = point
    return points, intervals


def source_rows(ds, raw):
    rows = [row for row in csv.DictReader(io.StringIO(raw.decode('utf-8'), newline=''))
            if row['table'] in TABLES]
    require({row['table'] for row in rows} == set(TABLES)
            and len({(row['run_id'], row['receipt_sha256']) for row in rows}) == 1,
            f'P25 export receipt or inventory mismatch: {ds}')
    for row in rows:
        yield dict(dataset=ds, export_index=f'results/evaluation/{ds}/{exports.INDEX}',
                   export_index_sha256=sha256(raw).hexdigest(), **row)


def csv_bytes(rows):
    stream = io.StringIO(newline='')
    fields = tuple(dict.fromkeys(field for row in rows for field in row))
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


@dataclass(frozen=True)
class Panel:
    field: str
    title: str
    scale: int = 1


FIGURES = {
    'operating_point': ('Calibrated micro detections and false alarms',
                        (Panel('micro_tp', 'Micro detections (images)'), Panel('fp', 'False alarms (images)')),
                        'Each arm uses its own per-product normal calibration cutoff. An alarm strictly exceeds it.'),
    'ranking': ('Anomaly score ranking',
                (Panel('auroc', 'Macro AUROC (%)', 100), Panel('ap', 'Macro AP (%)', 100)),
                'Ranking metrics average over products and use the original test scores.'),
    'score_changes': ('Test score changes across anomaly weights',
                      (Panel('score_changed_AP192_fraction', 'Scores changed vs AP192 (%)', 100),
                       Panel('score_changed_previous_fraction', 'Scores changed vs previous λ (%)', 100)),
                      'The first positive λ compares with RS000. Four of those edges also enable suppression. '
                      'Score changes compare exact test scores on the same images.'),
}


def draw(plt, tables, name):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    title, panels, footer = FIGURES[name]
    height = 2.7 + 2.25 * len(tables)
    fig = plt.figure(figsize=(15, height))
    grid = fig.add_gridspec(len(tables), 2, left=.092, right=.972, top=1 - 1.65 / height,
                           bottom=.8 / height, wspace=.21, hspace=.43)
    fig.text(.038, 1 - .24 / height, title, fontsize=18, weight='bold', va='top')
    fig.text(.038, 1 - .62 / height,
             f'P25 · Formal test splits · {SELECTOR.CELLS} input cells → {SELECTOR.BUDGET} retained · '
             'Common λ = 0 in the shaded column · Positive λ on a log₂ axis',
             fontsize=10, color=MUTED, va='top')
    handles = [Line2D([], [], color=color, ls=style, marker='o', ms=3, label=label)
               for label, color, style in STYLES.values()]
    handles.append(Line2D([], [], color=INK, ls='None', marker='D', mfc='white', ms=4.5,
                          label='Reused λ = 2, 4, 8'))
    if name != 'score_changes':
        handles.append(Line2D([], [], color=MUTED, ls=':', label='AP192'))
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.038, 1 - .93 / height), ncol=len(handles),
               frameon=False, borderaxespad=0, fontsize=8.7, handletextpad=.5, columnspacing=1.4)
    fig.text(.038, .19 / height, footer, fontsize=8.8, color=MUTED)
    new_at = [i for i, lam in enumerate(LEVELS) if lam not in (2., 4., 8.)]
    old_at = [i for i, lam in enumerate(LEVELS) if lam in (2., 4., 8.)]
    x_old = [LEVELS[i] for i in old_at]
    for i, (ds, points) in enumerate(tables.items()):
        for j, panel in enumerate(panels):
            sub = grid[i, j].subgridspec(1, 2, width_ratios=(.065, .935), wspace=.035)
            zero = fig.add_subplot(sub[0, 0], facecolor='#f1f4f8')
            ax = fig.add_subplot(sub[0, 1], sharey=zero)
            ax.tick_params(axis='y', labelleft=False)
            zero.set_xlim(-1., 1.)
            zero.set_xticks([0], ['0'])
            if i == 0:
                ax.set_title(panel.title, loc='left', fontsize=11, pad=8)
            if j == 0:
                zero.set_ylabel(DATASET_LABELS[ds], labelpad=12, fontsize=10, weight='medium')
            for state, path in PATHS.items():
                _, color, style = STYLES[state]
                values = [panel.scale * points[arm][panel.field] for arm in path[1:]]
                ax.plot(LEVELS, values, color=color, ls=style, marker='o', ms=2.7, markevery=new_at, lw=1.3)
                ax.plot(x_old, [values[k] for k in old_at], color=color, ls='None',
                        marker='D', ms=4, mfc='white', mew=.95, zorder=4)
            if panel.field in points[ZERO]:
                zero.plot(0, panel.scale * points[ZERO][panel.field], marker='o', ms=4.2, color=INK)
            if panel.field in points[AP]:
                for a in (zero, ax):
                    a.axhline(panel.scale * points[AP][panel.field], color=MUTED, ls=':', lw=1, zorder=1)
            ax.set_xscale('log', base=2)
            ax.set_xticks(TICKS, TICK_LABELS)
            ax.set_xlim(LEVELS[0] / 1.35, LEVELS[-1] * 1.35)
            ax.minorticks_off()
            for a in (zero, ax):
                a.tick_params(axis='x', labelbottom=i == len(tables) - 1, labelsize=8)
                a.grid(axis='y')
            zero.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=panel.scale == 1))
            zero.ticklabel_format(axis='y', style='plain', useOffset=False)
            lo, hi = ax.get_ylim()
            minimum_span = 1.5 if panel.scale == 1 else .02
            if hi - lo < minimum_span:
                mid = (lo + hi) / 2
                lo, hi = mid - minimum_span / 2, mid + minimum_span / 2
            ax.set_ylim(max(0, lo), min(100, hi) if panel.scale == 100 else hi)
    return fig


def render(tables):
    import matplotlib as mpl

    mpl.use('Agg')
    from matplotlib import pyplot as plt

    style = {'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK, 'axes.labelcolor': MUTED,
             'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
             'axes.spines.bottom': False, 'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0,
             'xtick.color': MUTED, 'ytick.color': MUTED, 'grid.color': GRID, 'grid.linewidth': .7,
             'figure.facecolor': 'white', 'axes.facecolor': 'white', 'svg.fonttype': 'path',
             'svg.hashsalt': 'e006-p25-residual-scale'}
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(style)
        for name, (title, _, _) in FIGURES.items():
            fig = draw(plt, tables, name)
            try:
                stream = io.BytesIO()
                fig.savefig(stream, format='svg', metadata={'Date': None, 'Title': f'E006 P25 · {title}',
                                                           'Creator': 'VTC Research / E006'})
                yield name + '.svg', stream.getvalue()
            finally:
                plt.close(fig)


def publish(destination, outputs, verify):
    require(all(0 < len(raw) < exports.LIMIT for raw in outputs.values()), 'invalid P25 curve artifact size')
    if verify or destination.exists():
        require(destination.is_dir() and {p.name for p in destination.iterdir()} == outputs.keys(),
                f'P25 curve output inventory differs: {destination}')
        changed = [name for name, raw in outputs.items() if (destination / name).read_bytes() != raw]
        require(not changed, f'P25 curve bytes differ in {destination}: {", ".join(changed)}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.rs-curves-', dir=destination.parent) as directory:
        stage = Path(directory) / 'curves'
        exports._publish(stage, outputs)
        stage.rename(destination)


def run(datasets, destination, verify=False):
    tables, intervals, sources, indexes = {}, [], [], {}
    for ds in datasets:
        path = exports._destination(STAGE, ds) / exports.INDEX
        indexes[path] = path.read_bytes()
        sources.extend(source_rows(ds, indexes[path]))
        tables[ds], pairs = collect(ds)
        intervals.extend(pairs)
    outputs = {'points.csv': csv_bytes([point for data in tables.values() for point in data.values()]),
               'paired_AP192.csv': csv_bytes(intervals), 'sources.csv': csv_bytes(sources), **dict(render(tables))}
    require(all(path.read_bytes() == raw for path, raw in indexes.items()), 'P25 export index changed while rendering')
    publish(destination, outputs, verify)
    print(f'{"Verified" if verify else "Rendered"} P25 {", ".join(datasets)} in {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', choices=exports.DATASETS, help='render one dataset in E006 scratch')
    parser.add_argument('--verify', action='store_true', help='compare the complete output inventory byte for byte')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'source E006 runtime.sh with GPU disabled')
    if args.preview:
        run((args.preview,), Path(os.environ['R']) / 'tmp' / 'rs_curves' / args.preview, args.verify)
    else:
        run(exports.DATASETS, OUT, args.verify)


if __name__ == '__main__':
    main()

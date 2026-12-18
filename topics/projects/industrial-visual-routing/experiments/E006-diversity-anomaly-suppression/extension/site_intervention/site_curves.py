"""Render P17 signed exports as deterministic dose curves and companion CSVs."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import io
from itertools import product
from math import isclose, isfinite
import os
from pathlib import Path
import sys

from site_routes import ADDITIONS, ARMS, K, REMOVALS


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'gpu_reports'))
from export_assess import DATASETS, SOURCE_FIELDS, read


OUT = HERE / 'results/curves'
EXPORTED = HERE / 'results/evaluation'
BASE = 'AP192'
METRICS = ('micro_tp', 'fp', 'tp', 'auroc', 'ap', 'micro_at_05')
SIZE = {'micro_tp': 'micro', 'fp': 'normal', 'tp': 'positive'}
RISK = ('all', 'low', 'high')
TRUTH = ('all', 'normal', 'micro', 'other')
SCORE = ('raw_delta', 'normal_adjusted_delta', 'cutoff_adjusted_delta')
SHIFTS = {'normal_mean_shift': 'normal_adjusted_delta_mean', 'cutoff_shift': 'cutoff_adjusted_delta_mean'}
ARM_DOSE = dict(zip(ARMS, product(K, REMOVALS, ADDITIONS), strict=True))
PALETTE = dict(critical='#007c78', placebo='#4054a2', tail='#ca5929', random='#825b98')
LABELS = dict(critical='Critical', placebo='Matched', tail='AP tail', random='Random')
COLOR_INK, COLOR_MUTE, COLOR_GRID = '#152c40', '#466177', '#dce5ea'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def arm(k, remove, add):
    return f'SITE_{k}_{remove}_{add}'


@dataclass(frozen=True)
class Contrast:
    group: str
    k: int
    remove: str
    add: str
    arms: tuple
    name: str = ''

    def tags(self):
        first, *rest = self.arms
        require(first[1] == 1, 'contrast must begin with its positive arm')
        expression = first[0] + ''.join(f' {"+" if weight == 1 else "-"} {a}' for a, weight in rest)
        return dict(group=self.group, k=self.k, remove=self.remove, add=self.add, terms=expression)

    def estimate(self, rows, field):
        values = [rows[a][field] for a, _ in self.arms]
        return '' if '' in values else sum(float(v)*w for v, (_, w) in zip(values, self.arms, strict=True))


def contrast_design():
    for a, (k, remove, add) in ARM_DOSE.items():
        yield Contrast(BASE, k, remove, add, ((a, 1), (BASE, -1)))
    for control, k, add in product(REMOVALS[1:], K, ADDITIONS):
        yield Contrast(control, k, 'critical', add,
                       ((arm(k, 'critical', add), 1), (arm(k, control, add), -1)))
    for k, remove in product(K, REMOVALS):
        yield Contrast('insert', k, remove, 'signal-ap',
                       ((arm(k, remove, 'signal'), 1), (arm(k, remove, 'ap'), -1)))
    for k, control in product(K, REMOVALS[1:]):
        yield Contrast('remove_by_insert', k, control, 'signal-ap',
                       ((arm(k, 'critical', 'signal'), 1), (arm(k, control, 'signal'), -1),
                        (arm(k, 'critical', 'ap'), -1), (arm(k, control, 'ap'), 1)),
                       f'critical-{control}_signal-ap_{k}')


DESIGN = tuple(contrast_design())


def keyed(rows, *keys):
    index = {tuple(row[key] for key in keys): row for row in rows}
    require(len(index) == len(rows), f'duplicate rows for {keys}')
    return index


def number(row, key):
    value = float(row[key])
    require(isfinite(value), f'nonfinite {key}: {row}')
    return value


def same(a, b):
    return isclose(a, b, rel_tol=0, abs_tol=1e-10)


def check_interval(row, point, family, label):
    point_low, point_high = (number(row, key) for key in ('low', 'high'))
    delta, radius, lo, hi = (number(row, key) for key in ('delta', 'radius', 'joint_low', 'joint_high'))
    valid, joint_valid = int(row['valid']), int(row.get('joint_valid', row['valid']))
    require(same(delta, point) and radius >= 0 and same(lo, delta-radius) and same(hi, delta+radius)
            and point_low <= point_high and 0 < joint_valid <= valid <= 2000
            and int(row['family']) == family, f'inconsistent interval: {label}')
    return radius, joint_valid


def check_switch(row, left, right, metric):
    plus, minus, both, neither = (int(row[f'{metric}_{side}'])
                                  for side in ('plus', 'minus', 'both', 'neither'))
    require(min(plus, minus, both, neither) >= 0
            and plus+minus+both+neither == int(left[SIZE[metric]]) == int(right[SIZE[metric]])
            and plus+both == number(left, metric) and minus+both == number(right, metric),
            f'inconsistent switch counts: {row["arm"]}, {row["reference"]}, {metric}')


def quality_rows(quality):
    base = quality[BASE]
    for a in (BASE, *ARMS):
        row = quality[a]
        k, remove, add = ARM_DOSE.get(a, (0, '', ''))
        require(row['category'] == 'ALL' and all(row[size] == base[size] for size in SIZE.values()),
                f'incompatible quality cohort: {a}')
        deltas = {f'{metric}_delta_vs_ap192': number(row, metric) - number(base, metric) for metric in METRICS}
        yield dict(dataset=row['dataset'], k=k, remove=remove, add=add, **{key: v for key, v in row.items()
                   if key != 'dataset'}, **deltas, beats_ap192_ap=int(deltas['ap_delta_vs_ap192'] > 0))


def interval_rows(ds, quality, data):
    paired = keyed(data['paired'], 'group', 'arm', 'reference', 'metric')
    switches = keyed(data['switches'], 'group', 'arm', 'reference')
    interactions = keyed(data['interactions'], 'group', 'contrast', 'metric')
    pair_total = sum(not spec.name for spec in DESIGN)
    require(len(switches) == pair_total and len(paired) == pair_total * len(METRICS)
            and len(interactions) == (len(DESIGN) - pair_total) * len(METRICS),
            f'{ds}: incomplete contrast inventory')
    family_sizes = {group: sum(spec.group == group for spec in DESIGN)
                    for group in {spec.group for spec in DESIGN}}
    bands = {}
    for spec, metric in product(DESIGN, METRICS):
        tags = spec.tags()
        if spec.name:
            key = (spec.group, spec.name, metric)
            row = interactions[key]
            extra = dict(contrast=spec.name, arm='', reference='')
        else:
            a, b = (a for a, _ in spec.arms)
            key = (spec.group, a, b)
            row = paired[(*key, metric)]
            extra = dict(contrast='', arm=a, reference=b)
            if metric in SIZE:
                check_switch(switches[key], quality[a], quality[b], metric)
        point = spec.estimate(quality, metric)
        band = check_interval(row, point, family_sizes[spec.group], (ds, *key))
        band_key = spec.group, metric
        require(band == bands.setdefault(band_key, band), f'{ds}: inconsistent family band {band_key}')
        counts = {side: switches[key][f'{metric}_{side}'] if not spec.name and metric in SIZE else ''
                  for side in ('plus', 'minus', 'both', 'neither')}
        yield dict(dataset=ds, **tags, **extra, metric=metric,
                   **{key: row[key] for key in ('delta', 'low', 'high', 'valid', 'radius', 'joint_low',
                                                'joint_high', 'family')},
                   joint_valid=band[1], **counts)


def cohort_rows(ds, rows, truths):
    selected = [row for row in rows if row['category'] == 'ALL']
    index = keyed(selected, 'risk', 'truth', 'arm')
    require(index.keys() == set(product(RISK, truths, ARMS)), f'{ds}: incomplete mechanism inventory')
    for (risk, truth, a), row in index.items():
        k, remove, add = ARM_DOSE[a]
        require((int(row['k']), row['remove'], row['add']) == (k, remove, add),
                f'{ds}: invalid mechanism arm {a}')
        n = int(row['images'])
        require(n >= 0 and n == int(index[risk, truth, ARMS[0]]['images']),
                f'{ds}: mismatched {risk}/{truth} cohort')
    return index


def response_rows(rows):
    for row in rows:
        raw = row['raw_delta_mean']
        shifts = {field: '' if raw == '' else float(raw) - number(row, adjusted)
                  for field, adjusted in SHIFTS.items()}
        yield dict(row, **shifts)


def mechanism_rows(ds, response, coverage, geometry):
    for risk, truth in product(RISK, TRUTH):
        score = {a: response[risk, truth, a] for a in ARMS}
        geom = {a: geometry[risk, truth, a] for a in ARMS}
        mask = {a: coverage[risk, truth, a] for a in ARMS} if truth == 'micro' else None
        n = score[ARMS[0]]['images']
        require(n == geom[ARMS[0]]['images'] and (mask is None or n == mask[ARMS[0]]['images']),
                f'{ds}: mechanism tables use different cohorts')
        for spec in DESIGN[len(ARMS):]:
            yield dict(dataset=ds, risk=risk, truth=truth, images=n, contrast=spec.name, **spec.tags(),
                       **{field: spec.estimate(score, field) for field in
                          ('alarm_rate', *(name + '_mean' for name in SCORE), *SHIFTS)},
                       **{field: spec.estimate(geom, field) for field in
                          ('ap_mass_mean', 'removed_ap_per_cell', 'added_ap_per_cell')},
                       mean_mask_fraction='' if mask is None else spec.estimate(mask, 'mean_mask_fraction'))


TABLES = ('quality', 'paired', 'interactions', 'switches', 'site_response', 'site_micro_coverage',
          'site_geometry', 'site_normal_reference')
DELETION = ('site_ksdd2_influence', 'site_ksdd2_witness')


def source_tables(ds, loader):
    for name in TABLES:
        yield name, loader('P17', ds, name)
    if ds == 'KSDD2':
        try:
            influence = loader('P17', ds, DELETION[0])
        except KeyError:
            return
        yield DELETION[0], influence
        yield DELETION[1], loader('P17', ds, DELETION[1])


def source_records(ds, names):
    with (EXPORTED / ds / 'index.csv').open(newline='', encoding='utf-8') as stream:
        rows = {row['table']: row for row in csv.DictReader(stream) if row['part'] == '1'}
    for name in names:
        yield dict(dataset=ds, table=name, **{field: rows[name][field] for field in SOURCE_FIELDS})


def collect(ds, loader=read):
    data = dict(source_tables(ds, loader))
    require(all(rows and all(r['dataset'] == ds for r in rows) for rows in data.values()),
            f'{ds}: invalid source dataset')
    quality = {a: row for (a,), row in keyed(data['quality'], 'arm').items()}
    response = cohort_rows(ds, list(response_rows(data['site_response'])), TRUTH)
    coverage = cohort_rows(ds, data['site_micro_coverage'], ('micro',))
    geometry = cohort_rows(ds, data['site_geometry'], TRUTH)
    output = dict(quality=list(quality_rows(quality)), contrasts=list(interval_rows(ds, quality, data)),
                  response=list(response.values()), coverage=list(coverage.values()), geometry=list(geometry.values()),
                  normal_reference=data['site_normal_reference'],
                  mechanism_contrasts=list(mechanism_rows(ds, response, coverage, geometry)))
    if DELETION[0] in data:
        influence = keyed(data[DELETION[0]], 'omitted_rows', 'arm')
        omissions = tuple(dict.fromkeys(rows for rows, _ in influence))
        witnesses = data[DELETION[1]]
        require(tuple(r['row'] for r in witnesses) == ('557', '958')
                and set(omissions) == {'', '557', '958', '557+958'}
                and influence.keys() == set(product(omissions, (BASE, *ARMS))),
                'KSDD2: incomplete deletion arms or witnesses')
        ids = {r['row']: r['image_id'] for r in witnesses}
        for (omitted, a), row in influence.items():
            matched = '+'.join(ids[j] for j in omitted.split('+')) if omitted else ''
            require(row['omitted_ids'] == matched, f'KSDD2: mismatched omission identity for {a}')
        output.update(ksdd2_ap_influence=list(influence.values()), ksdd2_witness=witnesses)
    return output, tuple(data)


def csv_bytes(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def publish(folder, outputs, verify=False):
    if verify:
        require(folder.is_dir() and {p.name for p in folder.iterdir()} == outputs.keys(),
                f'curve output inventory differs: {folder}')
    else:
        folder.mkdir(parents=True, exist_ok=True)
        require(not {p.name for p in folder.iterdir()} - outputs.keys(), f'unexpected files: {folder}')
    changed = [name for name, raw in outputs.items()
               if (folder / name).exists() and (folder / name).read_bytes() != raw]
    require(not changed, f'curve bytes differ in {folder}: {", ".join(changed)}')
    if not verify:
        for name, raw in outputs.items():
            path = folder / name
            if not path.exists():
                with path.open('xb') as stream:
                    stream.write(raw)


AXES = dict(micro_tp=('Micro detections (images)', 1), fp=('False alarms (images)', 1),
            auroc=('Macro AUROC (pp)', 100), ap=('Macro AP (pp)', 100))
DATASET_LABELS = dict(VisA='VisA', MVTec='MVTec AD', KSDD2='KSDD2')


def canvas(plt, datasets, titles, title, subtitle, footer):
    width, height = 14, 2.4 + 2.25 * len(datasets)
    fig, axes = plt.subplots(len(datasets), len(titles), figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=.078, right=.983, bottom=.87/height, top=1-1.56/height,
                        wspace=.27, hspace=.52)
    fig.text(.045, 1-.28/height, title, fontsize=18, weight='bold')
    fig.text(.045, 1-.55/height, subtitle, fontsize=10, color=COLOR_MUTE)
    fig.text(.045, .22/height, footer, fontsize=9, color=COLOR_MUTE)
    for ax, label in zip(axes[0], titles, strict=True):
        ax.set_title(label, fontsize=11, pad=8)
    return fig, axes


def style_axis(ax, ymax, *, baseline=False, integer=False, ylabel=''):
    from matplotlib.ticker import MaxNLocator

    ymax = max(ymax * 1.13, 1 if integer else .005)
    doses = (0, *K) if baseline else K
    ax.set_ylim(-ymax, ymax)
    ax.set_xlim(-.3, len(doses)-.7)
    ax.set_xticks(range(len(doses)), doses)
    ax.set_ylabel(ylabel, labelpad=5, fontsize=9)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=integer))
    ax.grid(axis='y')
    ax.axhline(0, linewidth=.9, color=COLOR_MUTE, alpha=.7, zorder=1)


def legend(fig, entries, *, columns):
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=color, linestyle=ls, marker=marker, markersize=4, label=label)
               for label, color, ls, marker in entries]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.04, 1-.64/fig.get_figheight()),
               ncol=columns, fontsize=9, frameon=False, columnspacing=1.6, borderaxespad=0)


def quality_figure(plt, tables):
    metrics = tuple(AXES)
    fig, axes = canvas(plt, tables, [AXES[m][0] for m in metrics], 'Quality across replacement doses',
                       'P17 • Changes from AP192 within each dataset',
                       'k = number of cells replaced, shown at evenly spaced tested doses. k = 0 reuses AP192. '
                       'Each replacement arm has a separately calibrated threshold. pp = percentage points.')
    legend(fig, [(LABELS[r], PALETTE[r], '-', 'o') for r in REMOVALS] +
           [('AP insertion', COLOR_MUTE, '-', 'o'), ('Signal insertion', COLOR_MUTE, '--', 's')], columns=6)
    for (ds, data), row in zip(tables.items(), axes, strict=True):
        quality = keyed(data['quality'], 'arm')
        for j, (metric, ax) in enumerate(zip(metrics, row, strict=True)):
            _, scale = AXES[metric]
            ymax = 0
            for remove, add in product(REMOVALS, ADDITIONS):
                values = [0] + [scale * number(quality[arm(k, remove, add),], metric + '_delta_vs_ap192') for k in K]
                ax.plot(range(len(values)), values, color=PALETTE[remove], linewidth=1.35,
                        ls='-' if add == 'ap' else '--', marker='o' if add == 'ap' else 's', ms=3)
                ymax = max(ymax, *map(abs, values))
            style_axis(ax, ymax, baseline=True, integer=scale == 1,
                       ylabel=DATASET_LABELS[ds] if j == 0 else '')
    return fig


def contrast_figure(plt, tables):
    titles = ('Critical − matched', 'Critical − tail / random (AP insert)',
              'Signal − AP insertion', 'Difference-in-differences (matched)')
    fig, axes = canvas(plt, tables, titles, 'Removal and insertion contrasts',
                       'P17 • Micro detections on VisA and MVTec AD. Average Precision on KSDD2.',
                       'Vertical segments show paired 95% intervals. Shading shows simultaneous 95% bands '
                       'within each signed contrast family. k is shown at evenly spaced tested doses.')
    blue, teal, orange, purple = (PALETTE[r] for r in ('placebo', 'critical', 'tail', 'random'))
    legend(fig, [('Matched control', blue, '-', 'o'), ('Critical arm', teal, '-', 'o'),
                 ('Tail control', orange, '-', 'o'), ('Random control', purple, '-', 'o'),
                 ('AP insertion', COLOR_MUTE, '-', 'o'), ('Signal insertion', COLOR_MUTE, '--', 's')], columns=6)
    panels = ((('placebo', 'critical', 'ap', blue), ('placebo', 'critical', 'signal', blue)),
              (('tail', 'critical', 'ap', orange), ('random', 'critical', 'ap', purple)),
              (('insert', 'critical', 'signal-ap', teal), ('insert', 'placebo', 'signal-ap', blue)),
              (('remove_by_insert', 'placebo', 'signal-ap', blue),))
    for (ds, data), row in zip(tables.items(), axes, strict=True):
        metric = 'ap' if ds == 'KSDD2' else 'micro_tp'
        _, scale = AXES[metric]
        lookup = keyed(data['contrasts'], 'group', 'k', 'remove', 'add', 'metric')
        for j, (ax, curves) in enumerate(zip(row, panels, strict=True)):
            ymax = 0
            for i, (group, remove, add, color) in enumerate(curves):
                records = [lookup[group, k, remove, add, metric] for k in K]
                delta, low, high, joint_low, joint_high = [
                    [scale * number(record, key) for record in records]
                    for key in ('delta', 'low', 'high', 'joint_low', 'joint_high')]
                x = [p + .075*(2*i-1) if len(curves) == 2 else p for p in range(len(K))]
                signal = add == 'signal'
                ax.fill_between(x, joint_low, joint_high, color=color, alpha=.14, linewidth=0)
                ax.vlines(x, low, high, color=color, alpha=.74, linewidth=1.15)
                ax.plot(x, delta, color=color, linewidth=1.45, ls='--' if signal else '-',
                        marker='s' if signal else 'o', ms=3.7)
                ymax = max(ymax, *(abs(v) for values in (delta, low, high, joint_low, joint_high) for v in values))
            style_axis(ax, ymax, integer=scale == 1,
                       ylabel=f'{DATASET_LABELS[ds]} ({"pp" if scale == 100 else "images"})' if j == 0 else '')
    return fig


def mechanism_figure(plt, tables):
    fig, axes = canvas(plt, tables, ('Low-risk micro', 'High-risk micro', 'Micro mask coverage',
                                    'Matched AP rank distance'),
                       'Score response, coverage and matching',
                       'P17 • AP insertion only. Score panels show critical minus matched removal.',
                       'Response uses Yes − No log probability. Mask coverage is the image-mean change from AP192. '
                       'Risk uses the frozen P4 z ≥ 2 rule. k is shown at evenly spaced tested doses.')
    scores = (('Raw', PALETTE['placebo'], '-'), ('Normal-centered', PALETTE['critical'], '--'),
              ('Threshold-adjusted', PALETTE['tail'], ':'))
    legend(fig, [(label, color, ls, 'o') for label, color, ls in scores] +
           [(LABELS[r], PALETTE[r], '-', 's') for r in REMOVALS], columns=7)
    for (ds, data), row in zip(tables.items(), axes, strict=True):
        mech = keyed(data['mechanism_contrasts'], 'group', 'risk', 'truth', 'k', 'remove', 'add')
        coverage = keyed(data['coverage'], 'risk', 'truth', 'arm')
        geometry = keyed(data['geometry'], 'risk', 'truth', 'arm')
        score_max = 0
        for risk, ax in zip(('low', 'high'), row[:2], strict=True):
            group = [mech['placebo', risk, 'micro', k, 'critical', 'ap'] for k in K]
            n = int(group[0]['images'])
            ax.text(.97, .93, f'n = {n}', transform=ax.transAxes, color=COLOR_MUTE, fontsize=9,
                    ha='right', va='top', bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=1))
            if n:
                for field, (_, color, ls) in zip(SCORE, scores, strict=True):
                    values = [number(record, field + '_mean') for record in group]
                    ax.plot(range(len(K)), values, color=color, ls=ls, marker='o', ms=3, linewidth=1.35)
                    score_max = max(score_max, *map(abs, values))
        style_axis(row[0], score_max, ylabel=f'{DATASET_LABELS[ds]} (score)')
        style_axis(row[1], score_max)
        ax = row[2]
        mask_max = 0
        for remove in REMOVALS:
            values = [100 * number(coverage['all', 'micro', arm(k, remove, 'ap')], 'mean_mask_fraction_delta')
                      for k in K]
            ax.plot(range(len(K)), values, color=PALETTE[remove], marker='s', ms=3, linewidth=1.35)
            mask_max = max(mask_max, *map(abs, values))
        style_axis(ax, mask_max, ylabel='pp')
        ax = row[3]
        values = [number(geometry['all', 'all', arm(k, 'placebo', 'ap')], 'placebo_ap_rank_distance_mean')
                  for k in K]
        ax.plot(range(len(K)), values, color=PALETTE['placebo'], marker='s', ms=3, linewidth=1.35)
        style_axis(ax, max(values), ylabel='Mean ranks')
        ax.set_ylim(0, max(1, max(values) * 1.13))
    return fig


def render(tables):
    import matplotlib as mpl

    mpl.use('Agg')
    from matplotlib import pyplot as plt

    style = {'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelcolor': COLOR_MUTE,
             'text.color': COLOR_INK, 'xtick.color': COLOR_MUTE, 'ytick.color': COLOR_MUTE,
             'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
             'axes.spines.bottom': False, 'axes.axisbelow': True, 'xtick.major.size': 0,
             'ytick.major.size': 0, 'grid.color': COLOR_GRID, 'grid.linewidth': .65,
             'figure.facecolor': 'white', 'axes.facecolor': 'white',
             'svg.fonttype': 'path', 'svg.hashsalt': 'ivr-e006-p17-site'}
    with mpl.rc_context(style):
        for name, title, plot in (('quality', 'Quality across replacement doses', quality_figure),
                                  ('contrasts', 'Removal and insertion contrasts', contrast_figure),
                                  ('mechanism', 'Score response, coverage and matching', mechanism_figure)):
            fig = plot(plt, tables)
            stream = io.BytesIO()
            fig.savefig(stream, format='svg',
                        metadata={'Date': None, 'Title': f'E006 P17 · {title}', 'Creator': 'VTC Research / E006'})
            plt.close(fig)
            yield name + '.svg', stream.getvalue()


def run(datasets, destination, verify=False):
    tables = {}
    records = defaultdict(list)
    for ds in datasets:
        data, names = collect(ds)
        tables[ds] = data
        for name, rows in data.items():
            records[name].extend(rows)
        records['sources'].extend(source_records(ds, names))
    outputs = {name + '.csv': csv_bytes(rows) for name, rows in records.items()}
    outputs.update(render(tables))
    publish(destination, outputs, verify)
    print(f'{"Verified" if verify else "Rendered"} {", ".join(datasets)}: {len(outputs)} files in {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', action='store_true', help='use checked local exports and write only to scratch')
    parser.add_argument('--verify', action='store_true', help='compare every output byte against a fresh rendering')
    parser.add_argument('datasets', nargs='*', metavar='DATASET', help='optional subset for preview')
    args = parser.parse_args()
    datasets = DATASETS
    destination = OUT
    if args.preview:
        requested = args.datasets or [d for d in DATASETS if (EXPORTED / d / 'index.csv').is_file()]
        if not requested or len(requested) != len(set(requested)) or set(requested) - set(DATASETS):
            parser.error('preview requires an available subset of VisA, MVTec, KSDD2')
        datasets = tuple(ds for ds in DATASETS if ds in requested)
        destination = Path(os.environ['R']) / 'tmp/site_curves' / '_'.join(datasets)
    elif args.datasets:
        parser.error('dataset selection is available only with --preview')
    run(datasets, destination, args.verify)


if __name__ == '__main__':
    main()

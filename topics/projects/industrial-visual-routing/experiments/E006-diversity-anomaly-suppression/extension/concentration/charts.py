"""Deterministic P28 figures from accepted sweep, replay and permutation outputs."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO

import plots6 as style
from plots6 import Line2D, R, np, plt, ticker
import cp_choices as choices
import cp_reduce as sweep
from cp_reduce import CHUNKS, FULL, IMPROVE, K, M, OUT, ROOT, TAG, V
from cp_reduce import csv_rows, hashfile, load, require, run_dir

WITNESS = .35
WINDOWS = ((.25, .9), (.325, .375))
METRICS = ((V, 'micro_tp', 'Micro detections', 0, 1, style.BLUE),
           (V, 'fp', 'False positives', 1, 1, style.BLUE),
           (M, 'micro_tp', 'Micro detections', 0, 1, style.TEAL),
           (M, 'fp', 'False positives', 1, 1, style.TEAL),
           (K, 'ap', 'Anomaly AP', 1, 100, style.PURPLE))
INTERVAL_COLORS = ('#96c8c3', '#bd622d')
CURVE_TITLE = 'Where the concentration rule passes'
REPLAY_TITLE = 'Retention across 1,841 selected interval midpoints'


def accepted_csv(path, receipt):
    require(path.stat().st_size == receipt['bytes'] and hashfile(path) == receipt['sha256'],
            f'signed {path.name}')
    rows = csv_rows(path)
    require(len(rows) == receipt['rows'], f'row count {path.name}')
    return rows


def data():
    stamp = load(sweep.cd.LOCK)['stamp']
    replay_protocol = ROOT / 'replay-protocol.json'
    replay = load(replay_protocol)
    receipt = load(ROOT / 'paired/accepted.json')
    require(receipt['stamp'] == replay['stamp'] and replay['design']['protocol'] == stamp,
            'replay and sweep stamps')
    rows = accepted_csv(OUT / 'replay/overview.csv', receipt['overview'])
    protocol = ROOT / 'frequency/protocol.json'
    freq = load(ROOT / 'frequency/accepted.json')
    frequency = load(protocol)
    require(hashfile(protocol) == freq['protocol'] and frequency['stamp'] == replay['stamp']
            and frequency['replay'] == hashfile(replay_protocol), 'frequency and replay stamps')
    cases = accepted_csv(OUT / 'frequency/cases.csv', freq['tables']['cases'])
    counts = accepted_csv(OUT / 'frequency/summary.csv', freq['tables']['summary'])
    return stamp, rows, cases, counts


def intervals(joint, spans, column):
    return [(float(joint[start - 1]) if start else -np.inf, float(joint[stop]))
            for _, key, start, stop in spans if key == column]


def curve_data(stamp, rows):
    key = choices.ANCHOR
    parent = sweep.check(stamp)
    folder, doc, joint, axes = sweep.ab(stamp, key, parent['grid'][key])
    start, stop = next((a, b) for a, b in CHUNKS if a <= choices.POS < b)
    row = choices.POS - start
    _, archive = sweep.piece(folder, doc, start, stop)
    reduced = load(sweep.BUNDLE / 'accepted.json')
    require(reduced['spec']['stamp'] == stamp
            and reduced['spec']['parent'] == hashfile(run_dir(TAG) / 'accepted.json'),
            'reduction and native sweep receipt')
    panel = sweep.read(key, reduced)
    selected = [x for x in rows if x['cell'] == key and int(x['row']) == choices.POS
                and x['side'] == sweep.SIDE[0]]
    point, = (x for x in selected if x['group'] == 'grid' and float(x['t']) == WITNESS)
    census, = (x for x in csv_rows(OUT / 'panorama/cells.csv')
               if x['key'] == key and x['side'] == point['side'])
    require(int(census['axis']) == len(joint) == len(panel['axis'])
            and np.array_equal(joint, panel['axis']) and int(census['triggered']) + 1 == len(joint),
            'sweep axes and census')
    with archive as block:
        spans = block['spans']
        spans = spans[spans[:, 0] == row]
        cuts = panel['cuts']
        cuts = cuts[cuts[:, 0] == choices.POS]
        spans = spans[np.lexsort((spans[:, 3], spans[:, 2], spans[:, 1]))]
        require(np.array_equal(spans[:, 1:], cuts[:, 1:]), 'native and reduced intervals')
        limit = [intervals(joint, spans, condition) for condition in (FULL, IMPROVE)]
        require(all(bounds == [(float(r['left']), float(r['right'])) for r in selected
                               if r['group'] == group]
                    for bounds, group in zip(limit, ('complete', 'better'), strict=True)),
                'intervals and replay nominations')
        require(all(any(left < WITNESS <= right for left, right in bounds) for bounds in limit),
                'witness in both intervals')
        metrics = []
        for dataset, metric, _, index, scale, _ in METRICS:
            right = axes[dataset]
            native = block[dataset + ('_rank' if dataset == K else '_counts')]
            values = native[row, :, index] * scale
            level = np.searchsorted(right, WITNESS, side='left')
            require(len(values) == len(right) and
                    np.isclose(values[level], float(point[f'{dataset}_{metric}']) * scale,
                               atol=1e-10, rtol=0), 'raw sweep and replay witness')
            metrics.append((right, values, level))
    return metrics, limit


def heading(fig, label, title, description):
    fig.text(.043, .958, label, color=style.TEAL, fontsize=10, weight='bold')
    fig.text(.043, .911, title, color=style.INK, fontsize=20, weight='bold')
    fig.text(.043, .873, description, color=style.MUTE, fontsize=10)


def stair(ax, right, values, low, high, color, level):
    first, last = np.searchsorted(right, [low, high], side='left')
    edges = np.r_[low, right[first:last], high]
    current = values[first:last + 1]
    changes = np.flatnonzero(current[1:] != current[:-1]) + 1
    ax.stairs(current[np.r_[0, changes]], edges[np.r_[0, changes, len(edges) - 1]],
              baseline=None, color=color, linewidth=1.45, zorder=3)
    ax.axhline(values[0], color=style.MUTE, lw=.85, ls=(0, (4, 3)), zorder=2)
    ax.axvline(WITNESS, color=INTERVAL_COLORS[1], lw=.95, ls=(0, (2, 2)), zorder=2)
    ax.scatter(WITNESS, values[level], s=27, color=color, edgecolor='white', linewidth=.7, zorder=5)
    lower, upper = min(current.min(), values[0]), max(current.max(), values[0])
    pad = max((upper - lower) * .115, .33 if np.issubdtype(values.dtype, np.integer) else .08)
    ax.set(xlim=(low, high), ylim=(lower - pad, upper + pad))
    ax.grid(axis='y')
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, integer=values.dtype.kind in 'iu'))
    ax.tick_params(axis='x', labelbottom=False)
    ax.tick_params(axis='y', pad=5, labelsize=9)


def tracks(ax, window, ranges):
    low, high = window
    ax.set(xlim=window, ylim=(-.5, 1.5), yticks=[])
    for y, color, bounds in zip((1, 0), INTERVAL_COLORS, ranges, strict=True):
        ax.axhline(y, color=style.GRIDLINE, lw=3, zorder=0)
        for left, right in bounds:
            if left < high and right > low:
                ax.barh(y, min(high, right) - max(low, left), left=max(low, left),
                        height=.53, color=color, linewidth=0)
    ax.axvline(WITNESS, color=INTERVAL_COLORS[1], lw=.95, ls=(0, (2, 2)), zorder=3)
    ax.set_xlabel('CP30 concentration threshold, u', fontsize=10, labelpad=8)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
    ax.tick_params(axis='x', labelsize=9, pad=4)


def curve(stamp, rows):
    metrics, ranges = curve_data(stamp, rows)
    fig = plt.figure(figsize=(14.2, 8.5))
    heading(fig, 'E006  /  P28  /  THRESHOLD SWEEP', CURVE_TITLE,
            'H03 (MS0296 ≥ 1.4)  ·  CP30 (top 24 / top 96)  ·  HF04152  ·  X_RO_2_FO → X_RO_8_FR')
    fig.text(.043, .836, 'CP30 uses positive mass from the mean of three standardized blocks. Within H03, W uses the high endpoint when CP30 ≥ u.',
             color=style.MUTE, fontsize=10)
    fig.text(.188, .781, 'Full sweep', fontsize=12.5, weight='bold')
    fig.text(.545, .781, 'Around 0.35', fontsize=12.5, weight='bold')
    fig.text(.869, .781, 'At 0.35', fontsize=12.5, weight='bold')
    fig.text(.869, .753, 'W · CP30', color=style.INK, fontsize=9.5, weight='bold')
    fig.text(.936, .753, 'G', color=style.MUTE, fontsize=9.5, weight='bold')

    for i, ((dataset, _, title, _, scale, color), (right, values, level)) in enumerate(
            zip(METRICS, metrics, strict=True)):
        y = .658 - i * .102
        unit = '%' if scale == 100 else 'images'
        fig.text(.043, y + .045, dataset, fontsize=10.4, weight='bold', color=color, va='center')
        fig.text(.043, y + .019, f'{title} ({unit})', color=style.MUTE, fontsize=9.4, va='center')
        for x, window, width in zip((.188, .545), WINDOWS, (.30, .285), strict=True):
            ax = fig.add_axes([x, y, width, .083])
            stair(ax, right, values, *window, color, level)
        for x, value, fill in ((.869, values[level], color), (.936, values[0], style.MUTE)):
            label = f'{value:.2f}%' if scale == 100 else f'{value:d}'
            fig.text(x, y + .033, label, fontsize=12, color=fill, weight='bold', va='center')

    for (x, width), window in zip(((.188, .30), (.545, .285)), WINDOWS, strict=True):
        tracks(fig.add_axes([x, .171, width, .054]), window, ranges)
    fig.text(.043, .2115, 'Full intersection', fontsize=10, weight='bold', va='center')
    fig.text(.043, .1845, 'Full + beats G', fontsize=10, weight='bold', va='center')
    for i, (bounds, color) in enumerate(zip(ranges, INTERVAL_COLORS, strict=True)):
        left, right = bounds[0]
        fig.text(.043, .071 - i * .030, f'({left:.6f}, {right:.6f}]', fontsize=9.7,
                 color=style.INK, weight='bold')
        fig.add_artist(Line2D([.027, .036], [.076 - i * .030] * 2,
                             transform=fig.transFigure, color=color, lw=4))
    fig.text(.226, .071, 'Full = all 24 controls, all 12 readings, alarm headroom, micro recall at matched 5% FPR, and all product deletions.',
             color=style.MUTE, fontsize=9.1)
    fig.text(.226, .041, 'G uses the high endpoint whenever H03 fires. Each route is recalibrated by product. Both endpoint plateaus continue off axis.',
             color=style.MUTE, fontsize=9.1)
    fig.text(.864, .207, 'Dashed line marks G.\nDotted line marks\nu = 0.35.',
             color=style.MUTE, fontsize=8.5, linespacing=1.5, va='top')
    return fig


def stability_data(rows, cases, summary):
    complete = [r for r in rows if r['group'] == 'complete']
    retained = np.array([[int(r[f'{d}_best24']) for d in (V, M)] for r in complete])
    require(retained.min() >= 0 and retained.max() <= 2000, 'bootstrap denominators')
    retained = retained / 20.
    fp = np.array([r['extra_fp'] == '1' for r in complete])
    both = np.array([r['extra_both'] == '1' for r in complete])
    require(len(complete) == 1841 and fp.sum() == 138 and both.sum() == 23
            and not np.any(both & ~fp), 'replay sets')
    require(all(bool(f) == (min(float(r[f'{d}_min_fp']) for d in (V, M)) >= 1)
                and bool(b) == (bool(f) and min(float(r[f'{d}_min_micro']) for d in (V, M)) >= 2)
                for r, f, b in zip(complete, fp, both, strict=True)), 'single deletion margins')
    by_case = {(r['case'], r['condition']): r for r in summary if r['dataset'] == 'joint' and r['role'] == 'W'}
    points = [r['case'] for r in cases]
    observed, = (r['case'] for r in cases if r['group'] == 'grid' and float(r['t']) == WITNESS)
    require(len(points) == len(set(points)) == 14
            and set(points) == {r['case'] for r in rows if r['group'] == 'better'} | {observed},
            'conditional permutation subset')
    values = np.empty((len(points), 3), dtype=int)
    for i, case in enumerate(points):
        for j, condition in enumerate(('raw', 'full', 'gain')):
            result = by_case[case, condition]
            count = int(result['permuted'])
            require(int(result['original']) == 1 and int(result['permutations']) == 511
                    and int(result['including_original']) == count + 1 and 0 <= count <= 511,
                    'permutation denominator and original pass')
            values[i, j] = count
    return retained, fp, both, points, observed, values


def replay(rows, cases, summary):
    retained, fp, both, points, observed, values = stability_data(rows, cases, summary)
    fig = plt.figure(figsize=(14.2, 8.1))
    heading(fig, 'E006  /  P28  /  CONDITIONAL REPLAY', REPLAY_TITLE,
            'Two diagnostics on the same images used to select the intervals and the matched-frequency observation points')
    fig.text(.070, .809, 'Paired bootstrap by dataset', weight='bold', fontsize=12.7)
    fig.text(.070, .778, 'Percent of 2,000 draws passing all 24 controls at original scores',
             color=style.MUTE, fontsize=9.6)
    fig.text(.573, .809, 'Matched-frequency permutations', weight='bold', fontsize=12.7)
    fig.text(.573, .778, 'Permutations passing in all three datasets (out of 511 per point)',
             color=style.MUTE, fontsize=9.6)
    fig.text(.573, .747, 'All 14 original assignments pass each condition.',
             color=style.MUTE, fontsize=9.4)

    ax = fig.add_axes([.070, .265, .407, .471])
    stylegroups = ((~fp, '#567286', 'o', 12, .24, 0),
                   (fp & ~both, style.TEAL, 'o', 29, .85, .6),
                   (both, INTERVAL_COLORS[1], 'D', 38, 1., .66))
    for layer, (use, color, marker, size, alpha, line) in enumerate(stylegroups, 3):
        ax.scatter(*retained[use].T, color=color, marker=marker, s=size, alpha=alpha,
                   edgecolor='white' if line else 'none', linewidth=line, zorder=layer)
    ax.set(xlim=(20, 80), ylim=(5, 51), xticks=np.arange(20, 81, 10), yticks=np.arange(10, 51, 10),
           xlabel='VisA retention (%)', ylabel='MVTec retention (%)')
    ax.grid(axis='both')
    ax.tick_params(pad=5)
    legend = [
        Line2D([], [], ls='', marker='o', color='#567286', alpha=.6, label='Other selected midpoints'),
        Line2D([], [], ls='', marker='o', color=style.TEAL, label='≥1 fewer false positive after every deletion (138 incl. diamonds)'),
        Line2D([], [], ls='', marker='D', color=INTERVAL_COLORS[1],
               label='Also ≥2 more micro detections after every deletion (23)'),
    ]
    ax.legend(handles=legend, frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(-.025, -.15),
              handletextpad=.5, borderaxespad=0.)

    ypos = np.arange(len(points))
    columns = (('Raw-score pass', style.BLUE), ('Full intersection', style.TEAL), ('Beats G', INTERVAL_COLORS[1]))
    for j, (label, color) in enumerate(columns):
        x = .573 + j * .137
        panel = fig.add_axes([x, .265, .119, .427])
        panel.text(0, 1.035, label, transform=panel.transAxes, fontsize=9.4, weight='bold', color=color)
        for i, case in enumerate(points):
            if case == observed or i % 2 == 0:
                panel.axhspan(i - .45, i + .45, color='#fbefe6' if case == observed else style.LIGHT, zorder=0)
        panel.hlines(ypos, np.zeros(len(points)), values[:, j], color=color, lw=1.2, zorder=3)
        panel.scatter(values[:, j], ypos, s=21, color=color, edgecolor='white', lw=.55, zorder=4)
        for i, count in enumerate(values[:, j]):
            panel.text(629, i, str(count), ha='right', va='center', fontsize=8.3,
                       weight='bold' if points[i] == observed else 'normal')
        panel.set(xlim=(-10, 650), ylim=(len(points) - .5, -.5), xticks=[0, 250, 500], yticks=ypos)
        panel.set_yticklabels([case if case != observed else f'{case}*' for case in points] if j == 0 else [])
        panel.tick_params(axis='both', labelsize=8.3, pad=5)
        panel.grid(axis='x')
    fig.text(.573, .194, '* CQ01855 is the H03 · CP30 · HF04152 witness at u = 0.35.',
             color=style.MUTE, fontsize=9.2)
    fig.text(.043, .078, 'Bootstrap draws resample calibration and test groups, recalibrate, and recalculate the 24-control comparison for each dataset.',
             color=style.MUTE, fontsize=9.2)
    fig.text(.043, .048, 'Permutations keep product and split, image groups, and high-endpoint counts fixed within H. G uses the high endpoint throughout H.',
             color=style.MUTE, fontsize=9.2)
    return fig


def render(fig, name, title, destination, verify, preview):
    with BytesIO() as stream:
        fig.savefig(stream, format='svg', metadata={'Date': None, 'Title': title, 'Creator': 'VTC Research / E006'})
        svg = stream.getvalue()
    path = destination / (name + '.svg')
    if verify or (path.exists() and not preview):
        require(path.read_bytes() == svg, f'figure drift {path}')
    else:
        destination.mkdir(parents=True, exist_ok=True)
        path.write_bytes(svg)
    if preview:
        fig.savefig(destination / (name + '.png'), dpi=110)
    plt.close(fig)
    print(name, sha256(svg).hexdigest(), len(svg))


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preview', action='store_true')
    mode.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    style.configure()
    plt.rcParams.update({'font.family': ['DejaVu Sans'], 'svg.hashsalt': 'e006-p28', 'path.simplify': False})
    stamp, rows, cases, summary = data()
    destination = R / 'tmp/cp_charts' if args.preview else OUT
    render(curve(stamp, rows), 'cp30_curve', CURVE_TITLE, destination, args.verify, args.preview)
    render(replay(rows, cases, summary), 'replay_stability', REPLAY_TITLE, destination, args.verify, args.preview)


if __name__ == '__main__':
    main()

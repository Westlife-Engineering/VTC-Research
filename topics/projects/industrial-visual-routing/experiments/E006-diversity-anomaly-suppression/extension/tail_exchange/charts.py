"""P28d joint pass counts and KSDD2 test AP from the signed dose summary."""

from argparse import ArgumentParser
from csv import DictReader
from io import BytesIO, StringIO
from itertools import product
from math import isfinite
from pathlib import Path

from common6 import R, load, require, sha
import plots6 as style
from plots6 import Line2D, plt
from tx_pairs import DOSES, STRATEGIES

OUT = Path(__file__).resolve().parent / 'results'
RECEIPT = R / 'extension/tail_exchange/summary/accepted.json'
PREVIEW = R / 'tmp/tx_chart'
TITLE = 'Paired exchange dose and performance'
SEGMENTS, DRAWS = 13, 511
TOTAL_DRAWS = SEGMENTS * DRAWS
DOSE_LABELS = (*DOSES[:-1], 'All')
RANK_LABELS = ('Unrestricted pairing', 'Pairing within identical G scores')
COLORS = (style.TEAL, style.ORANGE, style.INDIGO)
STRATEGY_LABELS = ('Near risk', 'Far risk', 'Random')


def select_rows(rows, dataset, rank, scope):
    selected = [row for row in rows
                if (row['dataset'], row['rank'], row['scope']) == (dataset, rank, scope)]
    indexed = {(row['strategy'], row['dose']): row for row in selected}
    require(len(selected) == len(indexed) and indexed.keys() == set(product(STRATEGIES, DOSES))
            and all(int(row['draws']) == TOTAL_DRAWS for row in selected),
            f'signed coverage for {dataset}/{rank}/{scope}')
    return indexed


def read_summary():
    receipt = load(RECEIPT)
    cases = receipt['cases']
    require(len(cases) == len(set(cases)) == SEGMENTS + 1 and cases[-1] == 'CQ01855',
            'signed subsegment and witness coverage')
    signed = receipt['tables']['total']
    path = OUT / 'summary/total.csv'
    raw = path.read_bytes()
    require(len(raw) == signed['bytes'] and sha(raw) == signed['sha256'], f'signed table {path}')
    rows = list(DictReader(StringIO(raw.decode('utf-8'), newline='')))
    require(len(rows) == signed['rows'], f'signed row count {path}')

    joint = select_rows(rows, 'joint', 'all', 'both')
    for row in joint.values():
        full, over_g, both = (int(row[key]) for key in ('full', 'over_G', 'full_and_G'))
        require(0 <= full <= TOTAL_DRAWS and 0 <= over_g <= TOTAL_DRAWS
                and max(0, full + over_g - TOTAL_DRAWS) <= both <= min(full, over_g),
                'joint pass counts')
    counts = {key: {s: [int(joint[s, dose][key]) for dose in DOSES] for s in STRATEGIES}
              for key in ('full', 'full_and_G')}

    panels = []
    for rank in ('all', 'equal'):
        test = select_rows(rows, 'KSDD2', rank, 'test')
        images, changes = [], {strategy: [] for strategy in STRATEGIES}
        for dose in DOSES:
            volumes = {float(test[strategy, dose]['test_images']) for strategy in STRATEGIES}
            require(len(volumes) == 1, f'matched KSDD2 exchange volume for {rank}/{dose}')
            volume, = volumes
            require(isfinite(volume) and volume >= 0 and (not images or volume >= images[-1]),
                    f'nested KSDD2 exchange volume for {rank}/{dose}')
            images.append(volume)
            for strategy in STRATEGIES:
                ap = float(test[strategy, dose]['ap'])
                require(isfinite(ap) and -1 <= ap <= 1, f'KSDD2 AP delta for {rank}/{strategy}/{dose}')
                changes[strategy].append(100 * ap)
        panels.append((images, changes))
    return counts, panels


def bars(ax, values, format_value, ticks, limits, tick_labels, y_label):
    doses = range(len(DOSES))
    ax.set(xlim=(-.52, len(DOSES) - .48), ylim=limits, ylabel=y_label)
    ax.set_xticks(doses, tick_labels)
    ax.set_yticks(ticks)
    ax.tick_params(axis='both', labelsize=9, pad=5)
    ax.grid(axis='y')
    ax.axhline(0, color=style.MUTE, lw=.75, zorder=2)
    for i, (strategy, color, label) in enumerate(zip(STRATEGIES, COLORS, STRATEGY_LABELS, strict=True)):
        col = [index + (i - 1) * .26 for index in doses]
        ax.bar(col, values[strategy], width=.215, color=color, label=label, zorder=3)
        for xpos, value in zip(col, values[strategy], strict=True):
            offset = 3 if value >= 0 else -3
            ax.annotate(format_value(value), (xpos, value), xytext=(0, offset),
                        textcoords='offset points', ha='center',
                        va='bottom' if offset > 0 else 'top', color=style.INK, fontsize=8)


def make_figure(counts, panels):
    fig = plt.figure(figsize=(12.4, 8.7))
    left = .055
    style.heading(fig, TITLE, 'E006  /  P28d', width=left)
    legend = [style.Patch(facecolor=color, label=label)
              for color, label in zip(COLORS, STRATEGY_LABELS, strict=True)]
    fig.legend(handles=legend, loc='center right', bbox_to_anchor=(.955, 1 - .63 / fig.get_figheight()),
               ncol=3, frameon=False, handlelength=1.05, columnspacing=1.5, fontsize=10)

    fig.text(left, .865, 'A   Joint criteria across VisA, MVTec and KSDD2', fontsize=12, weight='bold')
    fig.text(left, .834, f'Calibration and test exchanged  ·  {SEGMENTS} subsegment midpoints × '
             f'{DRAWS} draws = {TOTAL_DRAWS:,} per setting  ·  extra witness excluded',
             color=style.MUTE, fontsize=9.7)
    columns = (.096, .555)
    outcomes = (('full', 'Pass full criteria', (0, 1000, 2000, 3000), (0, 3600)),
                ('full_and_G', 'Pass full criteria and improve over G', (0, 250, 500, 750, 1000), (0, 1050)))
    for x, (key, title, ticks, limits) in zip(columns, outcomes, strict=True):
        ax = fig.add_axes([x, .568, .392, .207])
        ax.set_title(title, fontsize=10.5, weight='bold', pad=9)
        bars(ax, counts[key], lambda value: f'{value:,}', ticks, limits, DOSE_LABELS, 'Passing draws')
    fig.text(left, .503, 'Each dose is a fraction of eligible anchor groups, rounded up within each stratum.',
             color=style.MUTE, fontsize=9.5)
    fig.add_artist(Line2D([left, .947], [.479, .479], transform=fig.transFigure,
                          color=style.GRIDLINE, lw=.8))

    fig.text(left, .442, 'B   KSDD2 test-only exchanges', fontsize=12, weight='bold')
    fig.text(left, .411, 'Mean change in average precision (AP) from W, across the same subsegments and draws',
             color=style.MUTE, fontsize=9.7)
    for x, title, (images, changes) in zip(columns, RANK_LABELS, panels, strict=True):
        ax = fig.add_axes([x, .133, .392, .217])
        ax.set_title(title, fontsize=10.5, weight='bold', pad=8)
        tick_labels = [f'{dose}\n{volume:.1f} images' for dose, volume in zip(DOSE_LABELS, images, strict=True)]
        bars(ax, changes, lambda value: f'{value:+.2f}'.replace('-', '−'),
             (-5, -4, -3, -2, -1, 0), (-5.45, .19), tick_labels, 'AP change (percentage points)')
    fig.text(left, .058, 'Below each dose is the mean number of test images exchanged per draw in both directions, '
             'shared by all three strategies.', color=style.MUTE, fontsize=9.5)
    fig.text(left, .031, 'W is the concentration rule. G is the original gate.',
             color=style.MUTE, fontsize=9.5)
    return fig


def render(fig, preview, verify):
    stream = BytesIO()
    fig.savefig(stream, format='svg', metadata={'Date': None, 'Title': f'P28d | {TITLE}',
                                               'Creator': 'VTC Research / E006'})
    svg = stream.getvalue()
    path = (PREVIEW if preview else OUT) / 'response.svg'
    record = {'path': str(path), 'sha256': sha(svg), 'bytes': len(svg)}
    if preview:
        PREVIEW.mkdir(parents=True, exist_ok=True)
        path.write_bytes(svg)
        png = PREVIEW / 'response.png'
        fig.savefig(png, dpi=130)
        record['png_sha256'] = sha(png.read_bytes())
    elif verify or path.exists():
        require(path.is_file() and path.read_bytes() == svg, f'missing or changed figure: {path}')
    else:
        with path.open('xb') as target:
            target.write(svg)
    plt.close(fig)
    return record


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preview', action='store_true', help='write only the scratch SVG and PNG')
    mode.add_argument('--verify', action='store_true', help='compare the saved SVG byte for byte')
    args = parser.parse_args()
    counts, panels = read_summary()
    style.configure()
    print(render(make_figure(counts, panels), args.preview, args.verify), flush=True)


if __name__ == '__main__':
    main()

"""P28b pass rates and alarm decomposition from the signed summary tables."""

from argparse import ArgumentParser
import csv
from io import BytesIO, StringIO
from pathlib import Path

from common6 import R, load, require, sha
import plots6 as style
from plots6 import Line2D, np, plt

OUT = Path(__file__).resolve().parent / 'results'
RECEIPT = R / 'extension/concentration_stability/results.json'
PREVIEW = R / 'tmp/st_chart'
TITLE = 'Concentration routing under resampling'
DATASETS = ('VisA', 'MVTec')
MODES = ('calibration_only', 'test_only', 'both')
MODE_LABELS = ('Calibration only', 'Test only', 'Joint')
ARMS = ('W', 'G')
ARM_COLORS = (style.INDIGO, '#597086')
EFFECTS = ('answer_at_g', 'threshold_at_w', 'both')
EFFECT_LABELS = ('Answer\nat G', 'Threshold\nat W', 'Net')
EFFECT_COLORS = (style.TEAL, style.ORANGE, style.INK)
METRICS = ('micro_tp', 'fp')
METRIC_TITLES = ('Micro detections', 'False alarms')
SEGMENTS, BETTER, DRAWS = 1841, 13, 2000


def signed_rows(name, receipt):
    raw = (OUT / f'{name}.csv').read_bytes()
    require(len(raw) == receipt['bytes'] and sha(raw) == receipt['sha256'], f'signed {name}.csv')
    rows = list(csv.DictReader(StringIO(raw.decode('utf-8'), newline='')))
    require(len(rows) == receipt['rows'], f'row count {name}.csv')
    return rows


def read_inputs():
    tables = load(RECEIPT)['tables']
    groups = signed_rows('groups', tables['groups'])
    transfer = signed_rows('transfer_totals', tables['transfer_totals'])
    data = {}
    for dataset in DATASETS:
        rates = []
        for mode in MODES:
            row, = (r for r in groups if (r['axis'], r['level'], r['weight'], r['dataset'], r['mode'])
                    == ('group', 'complete', 'segments', dataset, mode))
            draws = int(row['draws'])
            w, g = (int(row[f'{arm}_all']) for arm in ARMS)
            require(int(row['points']) == SEGMENTS and draws == SEGMENTS * DRAWS,
                    f'{dataset} {mode} pass denominator')
            require(0 <= w <= draws and 0 <= g <= draws and w - g == int(row['net']),
                    f'{dataset} {mode} pass counts')
            rates.append((100 * w / draws, 100 * g / draws))

        row, = (r for r in transfer if
                (r['axis'], r['level'], r['weight'], r['dataset'], r['product'], r['assignment'])
                == ('group', 'better', 'segments', dataset, 'ALL', 'all'))
        require(int(row['points']) == BETTER, f'{dataset} decomposition denominator')
        effects = np.array([[float(row[f'{effect}_{metric}_mean']) for effect in EFFECTS]
                            for metric in METRICS])
        require(np.isfinite(effects).all() and
                np.allclose(effects[:, :2].sum(axis=1), effects[:, 2], atol=1e-10, rtol=0),
                f'{dataset} decomposition sum')
        data[dataset] = np.array(rates), effects
    return data


def pass_rates(ax, rates):
    x = np.arange(len(MODES))
    for offset, values, color in zip((-.18, .18), rates.T, ARM_COLORS, strict=True):
        ax.bar(x + offset, values, width=.31, color=color, zorder=3)
        for xpos, value in zip(x + offset, values, strict=True):
            ax.annotate(f'{value:.1f}%', (xpos, value), xytext=(0, 4), textcoords='offset points',
                        ha='center', va='bottom', color=color, fontsize=9.5, weight='bold')
    ax.set(xlim=(-.55, 2.55), ylim=(0, 105))
    ax.set_xticks(x, MODE_LABELS)
    ax.set_yticks((0, 25, 50, 75, 100), ('0%', '25%', '50%', '75%', '100%'))
    ax.tick_params(axis='x', labelsize=9.5, pad=6)
    ax.tick_params(axis='y', labelsize=9, pad=5)
    ax.grid(axis='y')


def decomposition(ax, values, metric):
    answer, threshold, net = values
    starts = (0, answer, 0)
    ends = (answer, answer + threshold, net)
    ax.axhline(0, color=style.MUTE, lw=.8, zorder=2)
    for i, after in enumerate(ends[:2]):
        ax.hlines(after, i + .27, i + .73, color=style.MUTE, lw=.8, ls='--', zorder=2)
    for i, (before, after, value, color) in enumerate(zip(starts, ends, values, EFFECT_COLORS, strict=True)):
        ax.bar(i, after - before, bottom=before, width=.54, color=color, zorder=3)
        ax.annotate(f'{value:+.2f}'.replace('-', '−'), (i, after), xytext=(0, 5 if value >= 0 else -5),
                    textcoords='offset points', ha='center', va='bottom' if value >= 0 else 'top',
                    color=color, fontsize=9.5, weight='bold')
    if metric == 'micro_tp':
        ax.set(ylim=(-1.55, 2.5), yticks=(-1, 0, 1, 2))
    else:
        ax.set(ylim=(-1.55, .35), yticks=(-1, -.5, 0))
    ax.set_xlim(-.51, 2.51)
    ax.set_xticks(range(len(EFFECT_LABELS)), EFFECT_LABELS)
    ax.tick_params(axis='x', labelsize=8.8, pad=5)
    ax.tick_params(axis='y', labelsize=8.5, pad=3)
    ax.grid(axis='y')


def make_figure(data):
    fig = plt.figure(figsize=(11.4, 7.25))
    style.heading(fig, TITLE, 'E006  /  P28b', width=.046)
    fig.text(.046, .853, 'A   Pass rate against all 24 controls', fontsize=12, weight='bold')
    fig.text(.046, .818, f'{SEGMENTS:,} complete segments, equally weighted  •  {DRAWS:,} paired draws '
             'per segment, dataset and mode', color=style.MUTE, fontsize=9.5)
    handles = [Line2D([], [], linestyle='none', marker='s', markersize=7, color=color, label=label)
               for color, label in zip(ARM_COLORS, ('W  Concentration rule', 'G  Original gate'), strict=True)]
    fig.legend(handles=handles, loc='center right', bbox_to_anchor=(.958, .853), frameon=False,
               ncol=2, columnspacing=1.2, handletextpad=.3, fontsize=9.4)

    fig.add_artist(Line2D([.046, .954], [.465, .465], transform=fig.transFigure,
                          lw=.8, color=style.GRIDLINE))
    fig.text(.046, .423, 'B   Change from G to W with calibration-only resampling', fontsize=12, weight='bold')
    fig.text(.046, .389, f'{BETTER} equally weighted “better” subsegments from P28  •  {DRAWS:,} paired draws '
             'per subsegment and dataset', color=style.MUTE, fontsize=9.5)
    fig.text(.046, .044, 'Answer at G switches from G to W answers with G thresholds fixed. '
             'Threshold at W switches from G to W thresholds with W answers fixed.', color=style.MUTE, fontsize=9.1)
    fig.text(.046, .022, 'Net is their sum. Values are mean changes in image counts (+ more, − fewer).',
             color=style.MUTE, fontsize=9.1)

    for i, dataset in enumerate(DATASETS):
        left = .085 + i * .454
        rates, effects = data[dataset]
        ax = fig.add_axes([left, .52, .409, .235])
        ax.set_title(dataset, fontsize=11, weight='bold', pad=5)
        pass_rates(ax, rates)
        fig.text(left + .409 / 2, .342, dataset, ha='center', fontsize=11, weight='bold')
        for j, (metric, title, values) in enumerate(zip(METRICS, METRIC_TITLES, effects, strict=True)):
            ax = fig.add_axes([left + j * .225, .115, .184, .173])
            ax.set_title(title, fontsize=9.5, weight='bold', pad=6)
            decomposition(ax, values, metric)
    return fig


def render(fig, verify, preview):
    stream = BytesIO()
    fig.savefig(stream, format='svg', metadata={'Date': None, 'Title': f'P28b | {TITLE}',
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
    print(render(make_figure(read_inputs()), args.verify, args.preview))

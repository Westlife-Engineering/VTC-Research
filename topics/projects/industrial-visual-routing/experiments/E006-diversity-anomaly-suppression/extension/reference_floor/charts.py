"""P27b. Midpoint pass rates and the false-alarm gap under resampling."""

from argparse import ArgumentParser
from pathlib import Path

import plots6 as ft
from plots6 import Line2D, R, csv_rows, np, plt, require

OUT = Path(__file__).resolve().parent / 'results'
DATASETS = ('VisA', 'MVTec')
MIDPOINTS = tuple(f'WP{i:05d}' for i in range(1, 13))
DRAWS = 2000
MODES = ('calibration_only', 'test_only', 'both')
MODE_LABELS = ('Calibration only', 'Test only', 'Joint')
RULES = ('pass24', 'fp_identity')
CONTRIBUTIONS = ('observed', 'calibration', 'test', 'interaction', 'new_reference', 'net')
CONTRIBUTION_LABELS = ('Observed', 'Calibration', 'Test', 'Interaction', 'Reference\nswitch', 'Net')
RULE_COLORS = (ft.INDIGO, ft.TEAL)


def read_inputs():
    summary = {(r['dataset'], r['mode']): r for r in csv_rows(OUT / 'summary.csv')}
    passes = {
        (r['dataset'], r['mode'], r['arm']): r
        for r in csv_rows(OUT / 'passes.csv')
        if r['arm'] in MIDPOINTS
    }
    attribution = {
        (r['dataset'], r['arm']): r
        for r in csv_rows(OUT / 'attribution.csv')
        if r['arm'] in MIDPOINTS and r['condition'] == 'all' and r['category'] == 'ALL'
    }
    data = {}
    for dataset in DATASETS:
        rates = []
        for mode in MODES:
            rows = [passes[dataset, mode, arm] for arm in MIDPOINTS]
            totals = summary[dataset, mode]
            require(int(totals['cases']) == len(rows) and
                    int(totals['draws']) == len(rows) * DRAWS, 'pass summary denominator')
            require(all(int(r['draws']) == DRAWS for r in rows), 'midpoint pass denominator')
            counts = np.array([[int(r[key]) for r in rows] for key in RULES])
            require(np.all((counts >= 0) & (counts <= DRAWS)) and
                    np.all(counts[0] <= counts[1]), 'midpoint pass counts')
            require(np.array_equal(counts.sum(axis=1), [int(totals[key]) for key in RULES]),
                    'pass summary drift')
            rates.append(100 * counts / DRAWS)

        rows = [attribution[dataset, arm] for arm in MIDPOINTS]
        require(all(int(r['draws']) == DRAWS for r in rows), 'midpoint attribution denominator')
        effects = np.array([[float(r[key]) for key in CONTRIBUTIONS] for r in rows])
        require(np.allclose(effects[:, :-1].sum(axis=1), effects[:, -1], atol=1e-10, rtol=0),
                'midpoint attribution sum')
        mean = effects.mean(axis=0)
        totals = summary[dataset, 'both']
        require(np.allclose(mean, [float(totals[key]) for key in CONTRIBUTIONS],
                            atol=1e-10, rtol=0), 'attribution summary drift')
        data[dataset] = np.array(rates), mean
    return data


def pass_rates(ax, rates):
    offsets = (-.158, .158)
    jitter = np.linspace(-.086, .086, len(MIDPOINTS))
    for i, group in enumerate(rates):
        for dx, color, values in zip(offsets, RULE_COLORS, group, strict=True):
            x = i + dx
            mean = values.mean()
            ax.scatter(x + jitter, values, s=20, color=color, alpha=.4, edgecolor='none', zorder=3)
            ax.scatter(x, mean, s=60, marker='D', color=color, edgecolor='white', lw=1, zorder=4)
            ax.annotate(f'{mean:.1f}%', (x, values.max()), xytext=(0, 6), textcoords='offset points',
                        ha='center', va='bottom', fontsize=9, color=color, weight='bold')
    ax.set(xlim=(-.52, 2.52), ylim=(0, 104))
    ax.set_xticks(range(len(MODES)), MODE_LABELS)
    ax.set_yticks((0, 25, 50, 75, 100), ['0%', '25%', '50%', '75%', '100%'])
    ax.tick_params(axis='x', labelsize=9.5, pad=7)
    ax.tick_params(axis='y', labelsize=9, pad=6)
    ax.grid(axis='y')


def false_alarm_gap(ax, effects):
    cumulative = np.cumsum(effects[:-1])
    ax.grid(axis='y')
    ax.axhline(0, color=ft.MUTE, lw=.9, zorder=1)
    for i, after in enumerate(cumulative):
        ax.hlines(after, i + .31, i + .69, color='#9bafbb', lw=.8, ls='--', zorder=2)
    for i, value in enumerate(effects):
        total = i in (0, len(effects) - 1)
        before = 0 if total else cumulative[i - 1]
        after = value if total else cumulative[i]
        color = ft.INK if total else ft.ORANGE if value > 0 else ft.INDIGO
        ax.bar(i, after - before, width=.62, bottom=before, color=color, zorder=3)
        end = max(before, after) if value >= 0 else min(before, after)
        ax.annotate(f'{value:+.2f}', (i, end), xytext=(0, 5 if value >= 0 else -5),
                    textcoords='offset points', ha='center', va='bottom' if value >= 0 else 'top',
                    color=color, fontsize=9, weight='bold' if total else 'normal')
    ax.set(xlim=(-.5, 5.5), ylim=(-4.7, 2.55))
    ax.set_xticks(range(len(CONTRIBUTIONS)), CONTRIBUTION_LABELS)
    ax.set_yticks((-4, -3, -2, -1, 0, 1, 2))
    ax.tick_params(axis='x', labelsize=9, pad=7)
    ax.tick_params(axis='y', labelsize=9, pad=6)


def make_figure(data):
    fig = plt.figure(figsize=(11.6, 7.35))
    ft.heading(fig, 'False alarms under paired resampling',
               'E006   /   P27b     •     12 selected midpoints per dataset     •     2,000 paired draws per midpoint',
               width=.047)
    fig.text(.047, .848, 'A   Pass rate by resampling mode', fontsize=12, weight='bold')

    legend = [
        Line2D([], [], marker='D', linestyle='none', color=color, markersize=6, label=label)
        for color, label in zip(RULE_COLORS, ('All 24 controls', 'Original FP leader(s) fixed'), strict=True)
    ]
    fig.legend(handles=legend, loc='center right', bbox_to_anchor=(.958, .855), frameon=False,
               ncol=2, handletextpad=.35, columnspacing=1.25, fontsize=9.8)

    fig.text(.047, .444, 'Small dots show midpoints. Diamonds and labels show means. '
             'The fixed-FP diagnostic uses the original leader(s) with scores from each draw.',
             color=ft.MUTE, fontsize=9.3)
    fig.add_artist(Line2D([.047, .955], [.415, .415], transform=fig.transFigure,
                          lw=.8, color=ft.GRIDLINE))
    fig.text(.047, .377, 'B   Decomposition of the joint false-alarm gap', fontsize=12, weight='bold')
    fig.text(.047, .351, 'Midpoint minus reference, in mean false-alarm counts. '
             'Positive values mean more false alarms at the midpoint.',
             fontsize=9.4, color=ft.MUTE)
    fig.text(.047, .027, 'The reference switch moves from the original FP leader(s) '
             'to the lowest-FP control in each joint draw.',
             fontsize=9.3, color=ft.MUTE)

    for i, dataset in enumerate(DATASETS):
        left = .074 + i * .471
        pass_ax = fig.add_axes([left, .508, .41, .277])
        gap_ax = fig.add_axes([left, .111, .41, .193])
        for ax in (pass_ax, gap_ax):
            ax.set_title(dataset, fontsize=11, weight='bold', pad=5)
        rates, effects = data[dataset]
        pass_rates(pass_ax, rates)
        false_alarm_gap(gap_ax, effects)
    return fig


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true', help='check the saved SVG against a fresh render')
    mode.add_argument('--preview', action='store_true', help='render an SVG and PNG in the run scratch area')
    args = cli.parse_args()
    ft.configure()
    ft.FIGS = OUT
    print(ft.display(make_figure(read_inputs()), 'diagnostics', 'P27b | False alarms under paired resampling',
                     args.verify, R / 'tmp/floor_preview' if args.preview else None))

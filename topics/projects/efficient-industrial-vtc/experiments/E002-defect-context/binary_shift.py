"""Release the matched, first-answer E002 binary score diagnostic for one locked batch."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from diagnostics import analysis, epoch_rank, receipts
from ivt import estimates
from ivt.spec import digest, put, sha
import panel_release as panel_tables


SIDES = ('visible', 'normal')  # epoch_rank expects the positive image first.
LABELS = {'full': 'Full', 'uniform': 'Uniform', 'visionselector': 'VisionSelector', 's0': '逐格 S0'}
BUDGETS = (192, 72)
ANCHOR = ('full', 576)
ARMS = (ANCHOR, *((selector, k) for selector in panel_tables.ROSTER for k in BUDGETS))
BIN_WIDTH = .5
SOURCE = Path(__file__)
check = panel_tables.check


def locked_inputs(args):
    proof = panel_tables.pinned(Path(args.effects[0]), args.effects[1])
    table_root = Path(args.tables[0])
    table = panel_tables.pinned(table_root / 'summary.json', args.tables[1])
    expected_split = 'sealed-review' if args.prelock_sha256 else 'design'
    matches = dict(cohort_sha256='cohort', calibration_sha256='calibration', runs_sha256='runs_sha256',
                   views='images', scope='scope', selectors='selectors')
    check(table['schema'] == 'e002-panel-tables-v1' and not table['disjoint']
          and panel_tables.subset(table, panel_tables.PINNED) == panel_tables.PINNED
          and table['scope'] == 'all' and table['split'] == expected_split
          and table['prelock_sha256'] == args.prelock_sha256
          and args.panel_sha256 == table['cohort_sha256']
          and (args.e001_runs is None) == bool(args.prelock_sha256)
          and 0 < table['pairs'] == table['frozen_pairs'] and table['views'] == table['pieces'] == 2*table['pairs']
          and table['interventions'][0] == args.effects[1]
          and table['script_sha256'] == sha(Path(panel_tables.__file__))
          and proof['analysis'] == 'effects' and proof['wrapper'] == sha(Path(receipts.__file__))
          and all(table[key] == proof[field] for key, field in matches.items()),
          'Panel, Effects and cohort locks describe different batches or code')
    raw = args.runs.read_bytes()
    jobs = [line.strip() for line in raw.decode().splitlines() if line.strip()]
    from hashlib import sha256
    check(sha256(raw).hexdigest() == proof['runs_sha256'] and jobs
          and len(jobs) == len(set(jobs)) and jobs == [row['run_id'] for row in proof['jobs']],
          'Job list differs from the accepted Effects receipts')
    endpoint, = {row['s0']['final_sha256'] for row in proof['jobs']}
    prefix = 'baseline-alarm-'
    panel_tables.check_files(table_root, {name: value for name, value in table['files'].items()
                                         if name.startswith(prefix)})
    baseline = list(panel_tables.rows(table_root, table, 'baseline-alarm'))
    return proof, table, jobs, endpoint, baseline


def paired_scores(items, n):
    pairs = {}
    pieces = set()
    views = set()
    for item in items:
        plan = item['plan']
        case, pair = plan['case'], plan['pair']
        side, view, piece = case['visibility'], plan['view_id'], case['piece']
        check(side in SIDES and view not in views and piece not in pieces
              and pair[side + '_view_id'] == view and pair[side + '_group_id'] == piece
              and item['category'] == case['category'] == pair['category'] and case['view'] == pair['camera'],
              'Repeated view or physical object, or inconsistent matched role')
        views.add(view)
        pieces.add(piece)
        key = plan['pair_id']
        info, sides = pairs.setdefault(key, (pair, {}))
        check(pair == info and pair['pair_id'] == key and side not in sides, 'Inconsistent physical pair')
        questions = [q for q in item['questions'] if q['kind'] == 'binary']
        check(len(questions) == 1, 'Expected one binary result per view')
        question = questions[0]
        check(tuple(question['labels']) == ('Yes', 'No') and question['truth'] == ('Yes' if side == 'visible' else 'No'),
              'Score order or target does not match the frozen side')
        starts = {(start['selector'], 576//start['divisor']): start['path_id'] for start in plan['starts']}
        check(starts.keys() == set(ARMS[1:]) and len(plan['starts']) == len(starts), 'Unexpected original-arm roster')
        paths = {ANCHOR: 'full', **starts}
        values = []
        for arm, path in paths.items():
            record = question['answers'][path]
            check(record['k'] == arm[1], 'Unexpected original-arm token count')
            values.append(analysis._binary_values(record)[1])
        sides[side] = dict(zip(paths, values, strict=True))
    check(len(pairs) == n and all(set(sides) == set(SIDES) for _, sides in pairs.values()),
          'Missing or incomplete physical pairs')
    ordered = [row for _, row in sorted(pairs.items())]
    strata = [pair['category'] for pair, _ in ordered]
    scores = {arm: np.asarray([[sides[side][arm] for side in SIDES] for _, sides in ordered]) for arm in ARMS}
    return scores, strata


def audit_baseline(scores, baseline, n, threshold):
    expected = {(selector, str(k), side) for selector, k in ARMS[1:] for side in SIDES}
    seen = set()
    for row in baseline:
        key = row['selector'], row['k'], row['visibility']
        check(key in expected and key not in seen and
              tuple(row[name] for name in ('comparison', 'kind', 'area', 'subset', 'phase')) ==
              ('full-vs-original', 'binary', 'all', 'available', 'first')
              and json.loads(row['terms']) == [['full', -1], ['original', 1]]
              and all(int(row[name]) == n for name in ('n', 'eligible', 'first_n'))
              and not any(int(row[name]) for name in ('missing_initial', 'missing_replay')),
              'Wrong first-answer panel row or denominator')
        seen.add(key)
        selector, k, side = key
        col = SIDES.index(side)
        full, short = (scores[arm][:, col] for arm in (ANCHOR, (selector, int(k))))
        a, b = full > threshold, short > threshold
        check(all(len(value) == n for value in (full, short)) and
              np.allclose(json.loads(row['arms_s']), [full.mean(), short.mean()], rtol=1e-9, atol=1e-10) and
              math.isclose(float(row['s']), (short - full).mean(), rel_tol=1e-9, abs_tol=1e-10) and
              np.allclose(np.asarray(json.loads(row['arms_tau_alarm'])) * n, [a.sum(), b.sum()], rtol=0, atol=1e-7) and
              [float(row[field]) for field in ('new_yes_tau', 'removed_yes_tau', 'both_yes_tau', 'neither_yes_tau')] ==
              [(~a & b).sum(), (a & ~b).sum(), (a & b).sum(), (~a & ~b).sum()],
              'Raw scores, threshold alarms or their paired changes differ from the frozen panel')
    check(seen == expected, 'Incomplete frozen baseline alarm table')


def summarize(scores, strata, threshold, draws, seed):
    n = len(strata)
    # Reuse the same pair multiplicities for Full and every short set.
    weights = np.vstack((np.ones(n, dtype=int), estimates.cluster_counts(strata, repeats=draws, seed=seed)))
    full = scores[ANCHOR]
    reference = epoch_rank.ranking(full, weights)
    enough_variation = max(Counter(strata).values()) > 1
    table = []
    for arm, x in scores.items():
        ranking = reference if arm == ANCHOR else epoch_rank.ranking(x, weights)
        difference = ranking['auroc'] - reference['auroc']
        interval = arm != ANCHOR and enough_variation
        lo, hi = np.quantile(difference[1:], (.025, .975)) if interval else (None, None)
        row = dict(selector=arm[0], k=arm[1], auroc=ranking['auroc'][0], ap=ranking['ap'][0],
                   delta_auroc=difference[0], delta_auroc_lo=lo, delta_auroc_hi=hi)
        for column, side in enumerate(SIDES):
            delta = x[:, column] - full[:, column]
            alarm, full_alarm = x[:, column] > threshold, full[:, column] > threshold
            stats = dict(n=n, mean_s=x[:, column].mean(), median_s=np.median(x[:, column]),
                         delta_mean=delta.mean(), delta_median=np.median(delta),
                         s_up=int((delta > 0).sum()), s_down=int((delta < 0).sum()),
                         threshold_ties=int((x[:, column] == threshold).sum()),
                         alarms=int(alarm.sum()), alarm_rate=alarm.mean(),
                         new_alarms=int((alarm & ~full_alarm).sum()), removed_alarms=int((~alarm & full_alarm).sum()))
            row.update({f'{side}_{key}': value for key, value in stats.items()})
        table.append(row)
    return table


def cumulative(values, edges):
    """Query the empirical CDF only on the shared plotting grid and at the frozen threshold."""
    return np.searchsorted(np.sort(values), edges, side='right') / len(values)


def plot(path, scores, table, threshold, heading, fonts):
    import curve_figures as theme
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    theme.configure(fonts)
    plt = theme.plt
    styles = {576: ('#64748B', (0, (4, 3))), 192: ('#16708A', '-'), 72: ('#AD4D20', '-')}
    limits = [float(np.floor(min(x.min() for x in scores.values()))),
              float(np.ceil(max(threshold, max(x.max() for x in scores.values()))))]
    limits[0] = math.floor(min(threshold, limits[0])) - BIN_WIDTH
    limits[1] += BIN_WIDTH
    edges = np.unique(np.r_[np.arange(limits[0], limits[1] + BIN_WIDTH/2, BIN_WIDTH), threshold])
    table_by_arm = {(row['selector'], row['k']): row for row in table}
    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(13, 7.15))
    fig.subplots_adjust(left=.086, right=.966, bottom=.145, top=.741, hspace=.45, wspace=.24)
    fig.text(.086, .951, heading, color='#16708A', weight='bold', va='top')
    fig.text(.086, .896, '压缩后，正常图和可见缺陷图的二元分数怎样移动？', fontsize=22, weight='bold', va='top')
    fig.text(.086, .828, '各线表示分数小于等于横轴值的图像比例。曲线向右移时，同一比例对应更高分。',
             color=theme.MUTED, va='top')
    handles = [Line2D([0], [0], color=color, linestyle=style, lw=2.2, label=label)
               for (color, style), label in zip(styles.values(), ('Full · 576 行', '短集 · 192 行', '短集 · 72 行'), strict=True)]
    handles.append(Line2D([0], [0], color='#363943', linestyle=':', lw=1.6,
                          label=f'固定阈值 τ = {threshold:.3f}'))
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.974, .817), frameon=False, ncol=4,
               fontsize=9.5, columnspacing=1.3)
    for i, side in enumerate(reversed(SIDES)):
        column = SIDES.index(side)
        for j, selector in enumerate(panel_tables.ROSTER):
            ax = axes[i][j]
            ax.set_title(f'{LABELS[selector]}  ·  {"正常图" if side == "normal" else "可见缺陷图"}',
                         loc='left', fontsize=11, weight='bold', pad=8)
            ax.set(xlim=limits, ylim=(0, 1.055), yticks=(0, .25, .5, .75, 1))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
            ax.grid(axis='y', color=theme.GRID, linewidth=.75)
            ax.axvspan(threshold, limits[1], color='#F4F0E8', alpha=.9, lw=0)
            ax.axvline(threshold, color='#363943', linestyle=':', lw=1.35)
            for arm in (ANCHOR, *((selector, k) for k in BUDGETS)):
                color, style = styles[arm[1]]
                ax.step(edges, cumulative(scores[arm][:, column], edges), where='post', color=color,
                        linestyle=style, lw=2.05 if arm == ANCHOR else 1.85)
            for x, k in zip((.02, .51), BUDGETS, strict=True):
                mean = table_by_arm[selector, k][side + '_delta_mean']
                ax.text(x, -.195, f'{k} 行均移 {mean:+.2f}', transform=ax.transAxes, color=styles[k][0], fontsize=9)
        axes[i][0].set_ylabel('累计图像比例')
    fig.supxlabel('首位分数 s = log P(Yes) − log P(No)', x=.525, y=.066, color=theme.INK, fontsize=11)
    fig.text(.086, .024, '底色为报警区 s > τ。分布按 0.5 分取格点并在 τ 处单列；均移为同图短集减 Full。',
             fontsize=9, color=theme.MUTED)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return dict(matplotlib=theme.mpl.__version__, fonts=theme.FONT, theme_sha256=sha(Path(theme.__file__)))


def write_table(path, table, heading):
    lines = [f'# {heading} · 二元初答分数', '',
             '均移和中位移都来自同图短集减 Full。括号内为相对 Full 的新增／撤销报警数。',
             'Δ AUROC 的区间按品类重抽整对实物，仅作描述。', '',
             '| 输入 | 行数 | 正常均分 | 正常均移／中位移 | 正常误报 | 可见均分 | 可见均移／中位移 | 可见检出 | AUROC | Δ AUROC［95% 区间］ | AP |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in table:
        full = row['selector'] == 'full'
        cells = [LABELS[row['selector']], str(row['k'])]
        for side in reversed(SIDES):
            r = {key.removeprefix(side + '_'): value for key, value in row.items() if key.startswith(side + '_')}
            shift = '—' if full else f"{r['delta_mean']:+.3f}／{r['delta_median']:+.3f}"
            alarm = f"{r['alarms']}/{r['n']}" + ('' if full else f"（+{r['new_alarms']}／−{r['removed_alarms']}）")
            cells.extend((f"{r['mean_s']:.3f}", shift, alarm))
        lo, hi = row['delta_auroc_lo'], row['delta_auroc_hi']
        change = '—' if full else f"{row['delta_auroc']:+.3f}"
        if lo is not None:
            change += f' ［{lo:+.3f}, {hi:+.3f}］'
        cells.extend((f"{row['auroc']:.3f}", change, f"{row['ap']:.3f}"))
        lines.append('| ' + ' | '.join(cells) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf8')


def execute(args):
    check(__debug__ and not args.output.exists() and not args.output.is_symlink(),
          'Enable Python assertions and use a new output directory')
    proof, table, jobs, endpoint, baseline = locked_inputs(args)
    methods = tuple(table['selectors'])
    cohort, threshold, band = receipts.reviewed_panel(args.panel, args.panel_sha256, methods, endpoint,
                                                     proof['calibration'], args.prelock_sha256)
    check(cohort.sealed == bool(args.prelock_sha256) and cohort.n == table['pairs'] and
          (threshold, band) == (table['threshold'], table['band']), 'Panel and original calibration disagree')
    names = cohort.selected('all', 0, 1)
    check(len(names) == proof['images'], 'Image roster differs from the accepted receipts')
    with TemporaryDirectory(prefix='.e002-binary-shift-') as temp:
        if args.e001_runs is None:
            ref, e001, e001_pin = None, [], None
        else:
            e001_pin = sha(args.e001_runs)
            keys = [row['run_id'] for row in proof['e001']]
            paths = {p.name: p for p in receipts.resolve_runs([], [args.e001_runs]) if p.name in keys}
            check(keys and len(keys) == len(set(keys)) and paths.keys() == set(keys)
                  and sha(args.e001_runs) == e001_pin, 'Missing or changed E001 original paths')
            listing = Path(temp) / 'originals.list'
            listing.write_text(''.join(f'{paths[k]}\n' for k in keys), encoding='utf8')
            ref, e001 = receipts.originals(listing)
        check(digest(e001) == digest(proof['e001']), 'E001 original receipts differ from accepted Effects')
        ledger, evidence = {}, []
        items = receipts.collect(jobs, cohort, methods, threshold, band, proof['calibration'], endpoint, ref,
                                 ledger, evidence, names)
        with redirect_stdout(StringIO()):
            scores, strata = paired_scores(items, table['pairs'])
        check(digest(evidence) == digest(proof['jobs']) and digest(ledger) == digest(proof['comparisons']),
              'Reverified receipts differ from accepted Effects')
    audit_baseline(scores, baseline, table['pairs'], threshold)
    summary = summarize(scores, strata, threshold, table['bootstrap_draws'], table['bootstrap_seed'])
    check(args.output.parent.is_dir(), 'Create the output parent before running')
    heading = f"E002 · Real-IAD · {'复核组' if cohort.sealed else '设计组'} · {len(strata)} 对实物"
    with TemporaryDirectory(prefix='.e002-binary-shift-', dir=args.output.parent) as temp:
        folder = Path(temp) / 'release'
        folder.mkdir()
        estimates.csv_write(folder / 'binary-shift.csv', summary)
        write_table(folder / 'binary-shift.md', summary, heading)
        rendering = plot(folder / 'binary-shift.png', scores, summary, threshold, heading, args.fonts)
        record = dict(schema='e002-binary-shift-v1', provenance='local-measurement',
                      **panel_tables.subset(table, ('split', 'pairs', 'views', 'threshold', 'band', 'cohort_sha256',
                                                   'prelock_sha256', 'calibration_sha256', 'runs_sha256',
                                                   'bootstrap_draws', 'bootstrap_seed')),
                      effects_evidence_sha256=args.effects[1], panel_summary_sha256=args.tables[1],
                      s0_final_sha256=endpoint, e001_runs_sha256=e001_pin, plot_bin_width=BIN_WIDTH,
                      categories=len(set(strata)), python=sys.version.split()[0], numpy=np.__version__,
                      code_sha256={p.name: sha(p) for p in map(Path, (SOURCE, receipts.__file__, analysis.__file__,
                                                                    epoch_rank.__file__, estimates.__file__,
                                                                    panel_tables.__file__))}, rendering=rendering,
                      files={p.name: {'sha256': sha(p), 'bytes': p.stat().st_size} for p in sorted(folder.iterdir())})
        put(folder / 'evidence.json', record)
        check(not args.output.exists() and not args.output.is_symlink(), 'Output directory appeared during verification')
        folder.rename(args.output)
    return sha(args.output / 'evidence.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--e001-runs', type=Path)
    parser.add_argument('--effects', nargs=2, metavar=('EVIDENCE_JSON', 'SHA256'), required=True)
    parser.add_argument('--tables', nargs=2, metavar=('PANEL_DIR', 'SHA256'), required=True)
    parser.add_argument('--panel', type=Path, default=receipts.DESIGN)
    parser.add_argument('--panel-sha256', default=receipts.DESIGN_SHA)
    parser.add_argument('--prelock-sha256')
    parser.add_argument('--fonts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    print('evidence', execute(parser.parse_args()), flush=True)


if __name__ == '__main__':
    main()

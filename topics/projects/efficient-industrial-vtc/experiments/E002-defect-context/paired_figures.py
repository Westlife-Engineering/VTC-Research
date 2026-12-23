"""Draw E002 cross-batch comparisons from a verified decision_tables release."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from decision_tables import BASE, CRITERIA, index
from panel_figures import BLUE, GREEN, GRID, INK, MUTED, ORANGE, ORDER, count, label, plt, theme, title
from panel_release import check, check_files, pinned, put, rows, sha


KEYS = tuple(ORDER[2:] + ORDER[:2])
BATCHES = ('design', 'review')
BATCH_NAMES = {'design': '设计组', 'review': '封存复核组'}
DIRECTIONS = {'supports': '支持预设方向', 'opposes': '反向', 'inconclusive': '区间跨零或贴零',
              'degenerate': '区间退化', 'no-interval': '区间缺失'}
PRIMARY = {'supports': '预设方向重复', 'opposes': '反向重复', 'not-established': '方向重复未成立'}
ALARMS = {'within': '界内', 'above': '超界', 'undetermined': '未确定'}
COLORS = {'visionselector': BLUE, 's0': GREEN, 'uniform': MUTED}
POSITIONS = (0, 1, 2, 3, 4.35, 5.35)
THRESHOLD_PP = 2


@dataclass(frozen=True)
class Estimate:
    mean: float | None
    low: float | None
    high: float | None
    interval: str

    @classmethod
    def from_row(cls, row, fields, n, direction=None):
        mean, low, high = (float(row[f]) if row[f] else None for f in fields)
        for value in (mean, low, high):
            check(value is None or (n > 0 and math.isfinite(value) and abs(value) <= 1),
                  'Invalid paired estimate')
        check((low is None) == (high is None) and
              (low is None or (mean is not None and low <= high)), 'Invalid paired interval')
        if direction is not None:
            check(direction in DIRECTIONS and (direction == 'no-interval') == (low is None),
                  'Inconsistent deletion direction')
        if low is None:
            interval = 'missing'
        elif direction == 'degenerate' or (direction is None and high - low <= 1e-10):
            interval = 'degenerate'
        else:
            interval = 'observed'
        return cls(*(100 * v if v is not None else None for v in (mean, low, high)), interval)


def read_deletion(row, batch):
    visible, edit, absent, n = (int(row[f'{batch}_{f}']) for f in
                                ('visible', 'edit_eligible', 'no_target_question', 'comparable'))
    check(0 <= n <= edit <= visible and absent == edit - n, 'Inconsistent deletion denominators')
    direction = row[f'{batch}_direction']
    estimate = Estimate.from_row(row, [f'{batch}_{f}' for f in ('delta', 'lo', 'hi')], n, direction)
    variants = [(row[f'{batch}_stable'], row[f'{batch}_stable_delta'], row[f'{batch}_stable_flipped'], '稳'),
                (row[f'{batch}_tight_n'], row[f'{batch}_tight_delta'], row[f'{batch}_tight_flipped'], '严')]
    if batch == 'design':
        variants.append((row['clean_n'], row['clean_delta'], row['clean_flipped'], '去重'))
    flipped, missing = [], []
    for size, delta, flip, name in variants:
        check(flip in ('', 'True', 'False'), 'Unknown sensitivity flag')
        if not size or not int(size) or not delta:
            missing.append(name)
        elif flip == 'True':
            flipped.append(name)
    parts = []
    if flipped:
        parts.append('反向 ' + '、'.join(flipped))
    if missing:
        parts.append('缺测 ' + '、'.join(missing))
    state = DIRECTIONS[direction] if n > 0 else '无可比题'
    return estimate, f'{n}/{edit}/{visible}', state, ' · '.join(parts)


def read_alarm(row):
    n = int(row['n'])
    check(n >= 0 and row['alarm_check'] in ('', *ALARMS), 'Invalid normal alarm record')
    estimate = Estimate.from_row(row, ('alarm_tau', 'alarm_tau_lo', 'alarm_tau_hi'), n)
    arms = json.loads(row['arms_tau_alarm']) if row['arms_tau_alarm'] else []
    denominator = f'n={n}'
    if n and arms:
        full, short = [count(v, n) for v in arms]
        check(0 <= full <= n and 0 <= short <= n, 'Invalid normal alarm counts')
        denominator = f'{full} → {short} / {n}'
    gate = ALARMS[row['alarm_check'] or 'undetermined']
    note = {'degenerate': '区间退化', 'missing': '区间缺失'}.get(estimate.interval, '')
    return estimate, denominator, gate, note


def load(reference):
    root, digest = Path(reference[0]), reference[1]
    report = pinned(root / 'summary.json', digest)
    check(report['schema'] == 'e002-two-panels-v1' and report['criteria_sha256'] == CRITERIA
          and report['script_sha256'] == sha(BASE / 'decision_tables.py')
          and report['provenance'] == 'local-measurement' and report['formal_acceptance'] == 'undetermined'
          and report['primary_result'] in PRIMARY, 'Wrong decision release')
    pinned(BASE / 'review_hypotheses.json', CRITERIA)
    check_files(root, report['files'])
    deletion = index(rows(root, report, 'deletion'), 'selector', 'k')
    alarm = index(rows(root, report, 'alarms'), 'batch', 'selector', 'k', 'visibility')
    check(set(deletion) == set(KEYS) and set(alarm) == {(b, *k, side) for b in BATCHES
          for k in KEYS for side in ('normal', 'visible')}, 'Incomplete or unexpected decision cells')
    for (selector, _), row in deletion.items():
        check(row['role'] == ('control' if selector == 'uniform' else 'primary'), 'Changed deletion roles')
    effects = {b: [read_deletion(deletion[k], b) for k in KEYS] for b in BATCHES}
    alarms = {b: [read_alarm(alarm[(b, *k, 'normal')]) for k in KEYS] for b in BATCHES}
    return report, effects, alarms


def format_pp(value):
    if value == 0:
        return '0.0'
    return f'{value:+.1f}'.replace('-', '−')


def report_text(estimate):
    if estimate.mean is None:
        return '缺测'
    mean = format_pp(estimate.mean)
    if estimate.low is None:
        return mean
    return f'{mean}  [{format_pp(estimate.low)}, {format_pp(estimate.high)}]'


def plot_point(ax, y, estimate, color):
    if estimate.mean is None:
        return
    if estimate.low is not None:
        ax.plot([estimate.low, estimate.high], [y, y], marker='|', ms=9, lw=1.9, color=color, zorder=3)
    marker, fill = {'observed': ('o', color), 'degenerate': ('D', 'white'),
                    'missing': ('o', 'white')}[estimate.interval]
    ax.plot(estimate.mean, y, marker=marker, ms=6.4, mfc=fill, mec=color, mew=1.4, zorder=4)


def comparison(data, digest, *, primary=None):
    deletion = primary is not None
    fig = plt.figure(figsize=(16, 7.3))
    if deletion:
        title(fig, '两批独立实物', '删除已选缺陷格后，严格定位准确率怎样变化',
              '移除缺陷格 D 减移除等量匹配普通格，两臂补相同新行。负值表示移除 D 后定位更差。',
              '分母依次为有定位题的可比实物、三种子均可编辑的实物、可见实物名册。'
              '敏感性标记中的稳为稳定重放、严为较严匹配、去重为设计组去掉重叠实物对。')
        verdict = '八格合取 · ' + PRIMARY[primary]
    else:
        title(fig, '两批独立实物', '压缩使正常图的阈值误报增加多少',
              '原短集减同题 Full。正常图依固定阈值 s > −0.8750000298023224 报警，虚线为 +2 点界限。',
              '各臂计数为阈值报警件数。上界 ≤ +2 点且区间非退化记界内，下界 > +2 点且区间非退化记超界。')
        verdict = '正常图误报检查 · 正式验收未确定'
    fig.text(.05, .090, verdict, color=INK, weight='bold', va='bottom', size=11)
    fig.text(.967, .090, '决策清单 SHA-256  ' + digest[:16], color=MUTED, ha='right', va='bottom', size=9)
    fig.text(.05, .128, '点为估计，线为配对 95% 区间，空心菱形为退化，空心圆为缺区间。'
             '数值按一位小数显示。', size=10, color=MUTED, va='bottom')

    extent = max([5] + [abs(v) for panel in data.values() for e, *_ in panel
                        for v in (e.mean, e.low, e.high) if v is not None])
    bound = math.ceil(extent / 5) * 5
    fig.text(.05, .697, '选择起点 · K 行', weight='bold', size=10, color=MUTED)
    for batch, left in zip(BATCHES, (.171, .578), strict=True):
        fig.text(left, .759, BATCH_NAMES[batch], weight='bold', size=15)
        fig.text(left + .034, .697, '可比/可编辑/名册' if deletion else 'Full → 短集 / 分母',
                 weight='bold', size=9.5, color=MUTED, ha='center')
        fig.text(left + .167, .697, '严格准确率差（百分点）' if deletion else '误报率差（百分点）',
                 weight='bold', size=9.5, color=MUTED, ha='center')
        fig.text(left + .260, .697, '估计值 [95% 区间]', weight='bold', size=9.5, color=MUTED)
        ax = fig.add_axes((left + .082, .218, .17, .456))
        ax.set(xlim=(-1.08 * bound, 1.08 * bound), ylim=(5.9, -.55), yticks=[],
               xticks=[-bound, -bound / 2, 0, bound / 2, bound])
        ax.tick_params(axis='x', labelsize=9)
        ax.grid(axis='x', color=GRID, linewidth=.85)
        ax.axvline(0, color=MUTED, lw=1.2, zorder=2)
        if not deletion:
            ax.axvline(THRESHOLD_PP, color=ORANGE, lw=1.2, ls='--', zorder=2)
        split = .218 + .456 * (5.9 - 3.675) / 6.45
        ax.axhline(3.675, color=GRID, lw=.9, zorder=1)

        for key, y, (estimate, n, state, note) in zip(KEYS, POSITIONS, data[batch], strict=True):
            ypos = .218 + .456 * (5.9 - y) / 6.45
            color = COLORS[key[0]]
            if batch == 'design':
                fig.text(.05, ypos, label(key), color=color, weight='bold', va='center', size=10.5)
            fig.text(left + .034, ypos, n, ha='center', va='center', size=10)
            plot_point(ax, y, estimate, color)
            fig.text(left + .260, ypos + .010, report_text(estimate), va='center', weight='bold', size=10)
            status = ' · '.join(part for part in (state, note) if part)
            fig.text(left + .260, ypos - .014, status, va='center', color=MUTED, size=9)
        if batch == 'design' and deletion:
            fig.text(.05, split + .014, '学习起点 · 四格/批', color=MUTED, weight='bold', size=9, va='center')
            fig.text(.05, split - .014, 'Uniform 对照 · 两格/批', color=MUTED, weight='bold', size=9, va='center')
    return fig


def render(args):
    report, deletion, alarms = load(args.decisions)
    theme.configure(args.fonts)
    check(not args.output.exists(), 'New destination required')
    digest = args.decisions[1]
    files = {}
    with TemporaryDirectory(dir=args.output.parent) as temp:
        folder = Path(temp) / 'charts'
        folder.mkdir()
        for name, data, kwargs in (('paired-deletion.png', deletion, {'primary': report['primary_result']}),
                                   ('paired-normal-alarm.png', alarms, {})):
            fig = comparison(data, digest, **kwargs)
            try:
                target = folder / name
                fig.savefig(target, dpi=155, metadata={'Decision summary SHA-256': digest})
            finally:
                plt.close(fig)
            files[name] = sha(target)
        sources = dict(schema='e002-paired-figures-v1', decisions_sha256=digest, criteria_sha256=CRITERIA,
                       decision_tables_sha256=report['script_sha256'], code_sha256=sha(Path(__file__)),
                       panel_style_sha256=sha(BASE / 'panel_figures.py'), theme_sha256=sha(Path(theme.__file__)),
                       fonts=theme.FONT, files=files, input_files={name: spec for name, spec in report['files'].items()
                       if name.startswith(('deletion-', 'alarms-'))})
        put(folder / 'sources.json', sources)
        folder.rename(args.output)
    print(sha(args.output / 'sources.json'), report['primary_result'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--decisions', nargs=2, metavar=('DIR', 'SHA256'), required=True)
    for name in ('fonts', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    render(parser.parse_args())

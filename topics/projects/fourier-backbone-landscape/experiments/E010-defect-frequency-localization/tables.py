"""Refresh five-row report tables from the two independent sets of aggregate CSVs."""
import csv
from pathlib import Path

LABELS = ['低频 1–4', '中低频 5–9', '中频 10–14', '中高频 15–19', '高频 20–23']


def table(rows, ds):
    arms = {m: [x for x in rows if x['dataset'] == ds and x['model'] == m]
            for m in ('DINO', 'CLIP')}
    fmt = lambda x, k: f'{float(x[k]):.3f}'
    def cells(row):
        return [f"{fmt(row, 'auc')} [{fmt(row, 'auc_lo')}, {fmt(row, 'auc_hi')}]",
                fmt(row, 'ap'), fmt(row, 'ratio')]
    a = arms['DINO'][0]
    assert all(r['ratio_n'] == a['images'] for arm in arms.values() for r in arm)
    text = [f"{int(a['images']):,} 张 · {int(a['groups']):,} 组 · 平均正格占比 "
            f"{float(a['positive']):.2%} [{float(a['positive_lo']):.2%}, {float(a['positive_hi']):.2%}]",
            '', '| k | DINOv2 AUROC [95% CI] | AP | R | CLIP AUROC [95% CI] | AP | R |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for name, dino, clip in zip(LABELS, *arms.values(), strict=True):
        assert dino['band'] == clip['band'] == name.split()[-1].replace('–', '-')
        text.append('| ' + ' | '.join([name, *cells(dino), *cells(clip)]) + ' |')
    return '\n'.join(text)


if __name__ == '__main__':
    report = Path('REPORT.md')
    content = report.read_text()
    for directory in (Path('results'), Path('results/extra')):
        with (directory / 'summary.csv').open() as f:
            rows = list(csv.DictReader(f))
        for ds in dict.fromkeys(r['dataset'] for r in rows):
            start, end = f'<!-- {ds} begin -->', f'<!-- {ds} end -->'
            assert content.count(start) == content.count(end) == 1
            content = content.split(start)[0] + start + '\n\n' + table(rows, ds) + '\n\n' + end + content.split(end)[1]
    report.write_text(content)

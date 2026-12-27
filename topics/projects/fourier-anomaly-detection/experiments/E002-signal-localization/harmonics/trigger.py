"""Build the pre-H decision sheet from the published D tables only."""
from __future__ import annotations

import argparse
from pathlib import Path

from redistribution.recheck import ARMS,flag,keyed,published,rows,sha256

DEST = Path(__file__).with_name('TRIGGER.md')


def material():
    folder,meta = published('redistribution')
    pairs = keyed(rows(folder/'contrasts.csv'),('arm','method','control'))
    table = keyed(rows(folder/'main.csv'))
    timing = keyed(rows(folder/'timing.csv'))
    eligible = []
    visible = []
    for a in ARMS:
        for prefix in ('DPhase','DLap'):
            comparisons = [pairs[a,prefix+'Low',prefix+c] for c in ('RMS','DC','Shuffle')]
            eligible.append(all(flag(r['fixed_support']) for r in comparisons))
            details = ' | '.join(f"{float(r['delta'])*100:+.2f}" for r in comparisons)
            n = sum(flag(r['fixed_support']) for r in comparisons)
            visible.append(f'| {a} | {prefix}Low | {details} | {n}/3 |')
        eligible.append(flag(pairs[a,'K16xCross','K16Near']['fixed_support']))
    if any(eligible):
        raise ValueError('The two joint trigger conditions are not both met. Review scope before locking H.')
    output = ['# 进入 H 的依据','',
        '2026-12-26 · local-measurement · [D 的全体比较](../results/redistribution/contrasts.csv) · '
        '[主表](../results/redistribution/main.csv) · [生成代码](trigger.py)','',
        '父 Run 为 `'+meta['run']+'`。发布回执 SHA-256 为 `'+sha256((folder/'evidence.json').read_bytes()).hexdigest()+'`。'
        '以下是锁定 H 之前的开发证据，不能作为独立确认。','',
        '## Q 的触发','',
        '各列为 10% 固定双窗覆盖率的配对点差，单位为百分点。两条 Low 在任一档均未同时通过三个同源对照。','',
        '| 档 | 候选 | 对 RMS | 对 DC | 对 Shuffle | 通过数 |','|---|---|---:|---:|---:|---:|',*visible,'',
        '## K16 的触发','',
        'K16xCross 在四档均未通过相对 K16Near 的固定窗条件。表中为各条件谱读出相对本档三个原对照中覆盖最高者的点差。'
        '部分消融可能比三项原对照强，因此 [H 计划](PLAN.md)另外保留两项 K16 主法与这八个读出的逐组比较。','',
        '| 档 | 原最强 | 对照覆盖 % | Cross | Raw | Uncentered | Scramble | T | D | H | Laplacian |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in ARMS:
        def value(m):
            return float(table[a,m]['coverage'])*100
        controls = ('K16RGB','K16Std','K16Near')
        name = min(controls,key=lambda m:(-value(m),float(table[a,m]['miss']),
                                          float(timing[a,m]['p50_ms']),m))
        diff = ' | '.join(f"{value('K16x'+m)-value(name):+.2f}" for m in
                        ('Cross','Raw','Uncentered','Scramble','T','D','H','Laplacian'))
        output.append(f'| {a} | {name} | {value(name):.2f} | {diff} |')
    output.extend(['','这两项触发只决定要不要检验其信息来源，不按单档结果挑参数或删档。'])
    return '\n'.join(output)+'\n'


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    text = material()
    if args.check:
        assert text==DEST.read_text(encoding='utf8')
    else:
        with DEST.open('x',encoding='utf8') as f:
            f.write(text)
    print('Verified both H triggers from D on all four scales')

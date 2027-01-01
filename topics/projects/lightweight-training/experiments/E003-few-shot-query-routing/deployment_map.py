"""Rebuild the E003 figure of prespecified same-budget deployment contrasts."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
import json
from pathlib import Path

from comparison_board import check, read

HERE = Path(__file__).resolve().parent
RESULT = HERE / 'results' / 'confirmation'
GREEN, GRAY, ORANGE, PURPLE = '#086757', '#54657b', '#a75220', '#79557f'
INK, MUTED = '#142c3f', '#486074'


def collect():
    spec = HERE / 'configs' / 'dev2-selection.json'
    check(sha256(spec.read_bytes()).hexdigest() ==
          'd0d1436df0c3bfc48db1108dc3fad017bba2260c80f9a41924ec6f49094dcd54', 'selection drift')
    review = json.loads(spec.read_bytes())['deployment_pairs']
    keys = [(r['base'], r['other']) for r in review]
    check(len(keys) == len(set(keys)) == 100, 'expected 100 signed directions')
    contrasts = []
    for split in ('dev1', 'dev2'):
        root = RESULT / split
        meta = json.loads((root/'source.json').read_bytes())
        check(meta['split'] == split and meta['support_seed'] == 42 and not meta['option_permutation']
              and meta['batch'] == 3 and meta['n'] == 192, 'not a primary result')
        rows = read(root, meta, 'pairs.csv')
        index = {(r['base'],r['other']):r for r in rows}
        check(len(index) == len(rows) == 699 and set(keys) <= index.keys(), 'incomplete contrasts')
        arms = {r['arm']: r for r in read(root, meta, 'arms.csv')}
        for a,b in keys:
            r = index[a,b]
            check(int(r['n']) == 96 and arms[a]['k'] == arms[b]['k'] in ('16','64'), 'budget or n')
            for field, delta in (('visible_joint','net'), ('normal_fpr','normal_fpr'),
                                 ('invisible_fpr','invisible_fpr')):
                check(int(arms[b][field])-int(arms[a][field]) == int(r[delta]), 'arm totals')
        contrasts.append(index)
    cells = defaultdict(list)
    by_k = {k: Counter() for k in (16,64)}
    for key in keys:
        pair = [d[key] for d in contrasts]
        x,y = (int(r['net']) for r in pair)
        k = int(arms[key[0]]['k'])
        kind = 'up' if min(x,y)>0 else 'zero' if x*y==0 else 'flip' if x*y<0 else 'down'
        by_k[k][kind] += 1
        if kind == 'up' and all(max(int(r['normal_fpr']),int(r['invisible_fpr']))<=0 for r in pair):
            by_k[k]['alarms'] += 1
            if all(float(r['ci_lo'])>0 for r in pair):
                by_k[k]['interval'] += 1
        cells[x,y].append(' → '.join(key))
    return cells, by_k


def figure(cells, by_k):
    def label(x, y, s, size=17, weight=400, color=INK, align='start'):
        return (f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                f'font-weight="{weight}" fill="{color}">{escape(str(s))}</text>')

    def rect(x,y,w,h,fill,r=6):
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>'

    def signed(n):
        return ('+' if n>0 else '−' if n<0 else '')+str(abs(n))

    total = by_k[16]+by_k[64]
    check(sum(len(v) for v in cells.values()) == sum(total[c] for c in ('up','down','flip','zero')) == 100,
          'deployment counts')
    check(all(-5<=x<=6 and -3<=y<=5 for x,y in cells), 'contrast outside the figure')
    text = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 645" role="img" aria-labelledby="t d">',
        '<title id="t">100 对同预算部署比较在两份开发数据上的三问净增件数</title>',
        f'<desc id="d">两个拆分都提高的有 {total["up"]} 对，其中两类误报都不增的有 '
        f'{total["alarms"]} 对，且两个区间下界均大于零的有 {total["interval"]} 对。</desc>',
        '<style>text{font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif}</style>',
        rect(0,0,1100,645,'#ffffff',0),
        label(37,49,'100 对部署比较在两个拆分中的表现',30,700),
        label(38,82,'每格数字是比较数。横、纵坐标分别是两份开发数据中，右侧配置比左侧多答对的工件数。',18,400,MUTED),
        label(37,126,'dev2   三问净增（件）',18,600),
    ]
    for j,y in enumerate(range(5,-4,-1)):
        cy=140+j*44
        text.append(label(65,cy+27,signed(y),17,700 if not y else 500,MUTED,'end'))
        for i,x in enumerate(range(-5,7)):
            cx=80+i*49
            members = cells.get((x,y),[])
            tone = GREEN if min(x,y)>0 else GRAY if x*y==0 else ORANGE if x*y<0 else PURPLE
            fill = '#e9eef2' if x*y==0 else '#f4f6f8'
            if members:
                text += ['<g>', '<title>'+escape('dev1 '+signed(x)+'，dev2 '+signed(y)+'\n'+'\n'.join(members))+'</title>',
                         rect(cx,cy,45,40,tone),label(cx+22.5,cy+27,len(members),19,700,'#fff','middle'),'</g>']
            else:
                text.append(rect(cx,cy,45,40,fill))
            if not j:
                text.append(label(cx+22.5,559,signed(x),17,700 if not x else 500,MUTED,'middle'))
    text += [label(372,592,'dev1   三问净增（件）',18,600,INK,'middle'),
             label(709,163,'三问变化',19,700)]
    for x,k in ((930,'K16'),(995,'K64'),(1060,'合计')):
        text.append(label(x,163,k,17,600,MUTED,'end'))
    for i,(name,category,tone) in enumerate((('都提高','up',GREEN),('至少一次持平','zero',GRAY),
                                             ('正负相反','flip',ORANGE),('都降低','down',PURPLE))):
        cy=206+i*43
        text += [rect(710,cy-16,16,16,tone,4),label(737,cy,name,18,500)]
        for x,v in ((930,by_k[16]),(995,by_k[64]),(1060,total)):
            text.append(label(x,cy,v[category],19,600,INK,'end'))
    text += [rect(699,370,371,164,'#edf6f4',10),
             label(719,406,f'在两次都提高的 {total["up"]} 对中',19,700,GREEN),
             label(718,454,f'{total["alarms"]} 对',25,700,GREEN),
             label(793,454,'两类误报在两次都不增加',17,500),
             label(718,504,f'{total["interval"]} 对',25,700,GREEN),
             label(793,496,'还满足两次三问净差的',17,500),
             label(793,520,'95% 区间下界均大于零',17,500),
             label(37,628,'每个拆分各 96 件可见缺陷。按产品整组配对重抽。多个比较共用工件和训练权重。',16,400,MUTED),
             '</svg>']
    return '\n'.join(text)+'\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    output = RESULT / 'deployment.svg'
    svg = figure(*collect())
    if parser.parse_args().check:
        check(output.read_text() == svg, 'refresh deployment.svg')
    else:
        output.write_text(svg)
    print(output.name, sha256(svg.encode()).hexdigest())

"""Plot E002 mask retention, downstream outcomes, and paired edits on one hashed cohort."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import curve_figures as theme
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from panel_release import PINNED, check, check_files, pinned, put, rows, sha, subset
from decision_tables import index


ORDER = [('uniform', '192'), ('uniform', '72'), ('visionselector', '192'),
         ('visionselector', '72'), ('s0', '192'), ('s0', '72')]
NAMES = {'uniform':'Uniform', 'visionselector':'VisionSelector', 's0':'逐格 S0'}
BLUE, GREEN, ORANGE = '#176CB9', '#007B69', '#B34519'
INK, MUTED, GRID = theme.INK, theme.MUTED, theme.GRID
EDITS = [('defect-remove', 'target-vs-ordinary', '移除 D'), ('defect-add', 'target-vs-ordinary', '补入 D'),
         ('factorial-near1', 'both-vs-d', '有 D 时加 C1'), ('factorial-near2', 'both-vs-d', '有 D 时加 C2'),
         ('factorial-near1', 'interaction', 'D 与 C1 交互'), ('factorial-near2', 'interaction', 'D 与 C2 交互'),
         ('background-remove', 'high-similarity-vs-ordinary', '移除相似格'),
         ('background-reverse', 'high-similarity-vs-ordinary', '加回相似格')]


def label(key):
    return NAMES[key[0]]+'  ·  '+key[1]


def title(fig, batch, heading, caption, note):
    fig.text(.05, .963, 'E002   /   Real-IAD   ·   '+batch, weight='bold', color=GREEN, va='top')
    fig.text(.95, .963, 'Qwen2.5-VL-7B   /   672²   /   576 行', color=MUTED, ha='right', va='top')
    fig.text(.05, .903, heading, fontsize=20, weight='bold', va='top')
    fig.text(.05, .829, caption, color=MUTED, va='top')
    fig.text(.05, .044, note, color=MUTED, fontsize=10, va='bottom')


def rect(ax, x, y, w, h, color, alpha=1):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, alpha=alpha, lw=0))


def count(value, n):
    v = float(value)*n
    check(0 <= n and abs(v-round(v)) <= .0001, 'Rate does not recover counts')
    return round(v)


def baseline(panel, geo, outcomes, binary, answers, joint):
    ref = None
    grid = []
    for key in ORDER:
        g = geo[key]
        visible = int(g['views'])
        check(visible == panel['pairs'], 'Selection denominator mismatch')
        methods = [[], []]
        for m in ('type', 'location', 'both', 'tau', 'fp'):
            if m == 'fp':
                r = binary[(*key, 'normal')]
            elif m == 'tau':
                r = binary[(*key, 'visible')]
            elif m == 'both':
                r = joint.get(key)
            else:
                r = answers.get((*key, m))
            if m in ('type', 'location', 'both') and int(outcomes[(*key, m)]['n']) == 0:
                check(r is None or int(r['n']) == 0, 'Unexpected answer on a missing task')
                for method in methods:
                    method.append((None, '缺题'))
                continue
            check(r is not None, 'Missing baseline on an answerable task')
            n = int(r['n'])
            check(0 < n <= visible, 'Invalid question denominator')
            field = 'both_correct' if m == 'both' else 'arms_tau_alarm' if m in ('fp','tau') else 'arms_strict_correct'
            pair = [count(v, n) for v in json.loads(r[field])]
            check(len(pair) == 2, 'Missing original or Full')
            if m != 'fp':
                source = outcomes[(*key, m)]
                check([int(source[k]) for k in ('n','full','original')] == [n,*pair],
                      'Geometry and paired QA readouts disagree')
            for i in range(2):
                methods[i].append((pair[i]/n, f'{pair[i]}/{n}'))
        if ref is None:
            ref = methods[0]
        check(methods[0] == ref, 'Different Full anchors')
        grid.append([(float(g['recall_macro']), f"{100*float(g['recall_macro']):.1f}%"),
                     (float(g['intact']), f"{count(g['intact'],visible)}/{visible}"), *methods[1]])
    return [[(1.,'100%'), (1.,f'{visible}/{visible}'), *ref], *grid]


def retention(batch, grid):
    fig = plt.figure(figsize=(13, 6.7))
    title(fig, batch, '缺陷格保留、自动问答与报警',
          '每格给出实测结果。横条为比例。类型与定位用严格生成，报警用共同阈值，正常误报越低越好。',
          '可见图一件一视角。格召回先按图、再按品类等权。两题均对仅指类型和绝对象限，缺题从相应分母扣除。')
    ax = fig.add_axes([.05,.128,.91,.64])
    ax.set(xlim=(-1.78,7.05), ylim=(6.62,-1.17))
    ax.axis('off')
    for i, name in enumerate(('格宏召回','全保留','类型答对','定位答对','两题均对','可见检出','正常误报')):
        ax.text(i+.44,-.84,name,ha='center',va='center',weight='bold', color=MUTED)
    for j, (name, row) in enumerate(zip(['Full  ·  576', *map(label,ORDER)], grid, strict=True)):
        if j in (0, 3, 4):
            rect(ax,-1.78,j-.48,8.78,.96,'#EFF5F8')
        ax.text(-1.7,j,name,weight='bold',va='center',fontsize=11)
        for i,(fraction, value) in enumerate(row):
            col = (BLUE if i<2 else GREEN if i<5 else '#795091' if i==5 else ORANGE)
            x = i+.08
            ax.text(x+.36,j-.09,value,ha='center',va='center',color=col,weight='bold')
            if fraction is None:
                continue
            rect(ax,x,j+.24,.72,.072,GRID)
            rect(ax,x,j+.24,.72*fraction,.072,col)
    return fig


def deletion(batch, data):
    fig = plt.figure(figsize=(13.4, 6.6))
    title(fig,batch,'删除已选缺陷格后，定位还答得对吗',
          '目标臂移除缺陷格 D，对照臂移除等量匹配普通格，两臂补相同行。横轴为严格定位准确率差，负值表示移除 D 后更差。',
          '每图先对三个干预种子取平均。线段为实物配对的 95% 区间。空心点表示区间缺失或零宽。没有合格图时留缺。')
    ax = fig.add_axes([.435,.203,.303,.468])
    extent = max([10]+[abs(100*float(r[f])) for r in data.values() for f in ('lo','hi','delta') if r[f]])
    bound = int(np.ceil(extent/5))*5
    ax.set(xlim=(-bound*1.12,bound*1.12), ylim=(5.5,-.5), yticks=[], xticks=np.linspace(-bound,bound,5))
    ax.set_xlabel('移除 D 减移除普通格（百分点）', labelpad=7)
    ax.grid(axis='x',color=GRID)
    ax.axvline(0,color=MUTED,lw=1)
    def put_text(x, y, text, weight='normal', color=INK, align='center'):
        fig.text(x,y,text,va='center',ha=align,weight=weight,color=color,fontsize=10.6)
    for x, text in ((.235,'可见'),(.31,'可编辑'),(.38,'可比'),(.583,'主对比'),(.784,'净差'),(.863,'稳定后'),(.937,'严匹配')):
        put_text(x,.721,text,'bold',MUTED)
    put_text(.055,.721,'起点与行数','bold',MUTED,'left')
    for i,key in enumerate(ORDER):
        r = data[key]
        y = .203 + (.468/6)*(5.5-i)
        col = BLUE if key[0]=='visionselector' else GREEN if key[0]=='s0' else MUTED
        put_text(.055,y,label(key),'bold',col,'left')
        for x, field in ((.235,'visible'),(.31,'edit_eligible'),(.38,'comparable')):
            put_text(x,y,r[field])
        if r['delta']:
            valid = r['direction'] not in ('no-interval','degenerate')
            if valid:
                ax.plot([float(r['lo'])*100,float(r['hi'])*100],[i,i],color=col,lw=2,zorder=3,marker='|',ms=7)
            ax.plot(float(r['delta'])*100,i,marker='o',mec=col,mfc=col if valid else 'white',ms=7,zorder=4)
        for x, field in ((.784,'delta'),(.863,'stable_delta'),(.937,'tight_delta')):
            put_text(x,y,f"{100*float(r[field]):+.1f}" if r[field] else '缺测',
                     'bold' if field=='delta' else 'normal',col if r[field] else MUTED)
    return fig


def contrast_grid(batch, effects):
    fig = plt.figure(figsize=(13.4,8))
    title(fig,batch,'哪些等长删改会改变自动题答案',
          '仅用可见缺陷图。严格准确率差（百分点）。蓝色为提高，橙色为下降。每格下方为可比实物数，缺测单列。',
          'C1、C2 为第一、第二圈邻域。交互为四臂差中差。相似格仅为自动代理。颜色深度在 ±15 点封顶，不表示统计显著。')
    for n,kind in enumerate(('type','location')):
        left = .166 + n*.406
        ax = fig.add_axes([left,.12,.387,.588])
        ax.set(xlim=(-.5,5.5),ylim=(7.5,-.5))
        ax.axis('off')
        ax.text(2.5,-1.23, '缺陷类型' if n==0 else '绝对象限', ha='center', weight='bold',fontsize=13)
        for i,key in enumerate(ORDER):
            if i%2 == 0:
                ax.text(i+.5,-.91,NAMES[key[0]],ha='center',fontsize=10,weight='bold')
            ax.text(i,-.61,key[1],ha='center',fontsize=10,color=MUTED)
            for j,(op,contrast,name) in enumerate(EDITS):
                if i==0 and n==0:
                    ax.text(-.69,j,name,ha='right',va='center',weight='bold',fontsize=11)
                r = effects.get((*key,kind,op,contrast))
                if not r or not int(r['n']):
                    ax.text(i,j,'缺测',ha='center',va='center',color=MUTED,fontsize=10)
                    continue
                v = float(r['correct_strict'])*100
                col = BLUE if v>=0 else ORANGE
                rect(ax,i-.48,j-.47,.96,.94,col,.045+.29*min(1,abs(v)/15))
                value = f'{v:+.1f}' if abs(v)>=.05 else '0.0'
                ax.text(i,j-.13,value,va='center',ha='center',weight='bold',color=INK,fontsize=10.4)
                ax.text(i,j+.21,'n='+r['n'],va='center',ha='center',color=MUTED,fontsize=8.5)
    return fig


def load(panel_ref, primary_ref, geom_ref):
    root, primary, geom = (Path(t[0]) for t in (panel_ref, primary_ref, geom_ref))
    src = pinned(root/'summary.json', panel_ref[1])
    meta = pinned(primary/'summary.json', primary_ref[1])
    g = pinned(geom/'evidence.json', geom_ref[1])
    check(src['schema']=='e002-panel-tables-v1' and not src['disjoint'] and subset(src,PINNED)==PINNED
          and src['scope'] in ('quick','all') and src['split'] in ('design','sealed-review')
          and (src['scope']=='all' or src['split']=='design')
          and (src['scope']=='quick' or src['pairs']==src['frozen_pairs'])
          and meta['schema']=='e002-primary-audit-v1' and g['schema']=='e002-baseline-geometry-v1'
          and g['effects']==src['interventions'][0] and meta['sources']==src['interventions']
          and g['cohort_sha256']==meta['cohort_sha256']==src['cohort_sha256']
          and g['prelock']==src['prelock_sha256'] and src['scope']==meta['scope']==g['scope']
          and src['pairs']==meta['pairs'] and g['sealed']==(meta['split']==src['split']=='sealed-review')
          and meta['split']==src['split'] and g['threshold']==src['threshold']
          and g['calibration']==src['calibration_sha256'], 'Incompatible plot sources')
    check_files(root,src['files'])
    check_files(primary,meta['tables'])
    check(all(Path(f).name==f and sha(geom/f)==s for f,s in g['tables'].items()), 'Changed selection data')
    def raw(name):
        with (geom/name).open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))
    features = index((r for r in raw('coverage.csv') if r['scope']=='all'),'selector','k')
    responses = index((r for r in raw('outcomes.csv') if r['scope']=='all' and r['retained']=='all'),
                      'selector','k','metric')
    binary = index(rows(root,src,'baseline-alarm'),'selector','k','visibility')
    answers = index((r for r in rows(root,src,'baseline-qa') if r['visibility']=='visible'),'selector','k','kind')
    joint = index((r for r in rows(root,src,'joint') if r['visibility']=='visible'
                   and r['comparison']=='full-vs-original'),'selector','k')
    edits = index((r for r in rows(root,src,'effects-qa') if r['visibility']=='visible' and not r['treated_rows']),
                  'selector','k','kind','comparison','contrast')
    audit = index(rows(primary,dict(files=meta['tables'],rows=meta['rows']),'primary'),'selector','k')
    check(set(audit)==set(features)==set(ORDER), 'Missing primary or selection cell')
    grid = baseline(src,features,responses,binary,answers,joint)
    for key in ORDER:
        r = edits.get((*key,'location','defect-remove','target-vs-ordinary'), {})
        check(int(audit[key]['comparable'])==int(r.get('n',0)) and audit[key]['delta']==r.get('correct_strict',''),
              'Mismatched deletion report')
    mark = '先导' if src['scope']=='quick' else '复核组' if g['sealed'] else '设计组'
    return f"{mark}   /   {src['pairs']} 对实物", grid, audit, edits


def render(args):
    theme.configure(args.fonts)
    label, grid, audit, edits = load(args.panel, args.primary, args.geometry)
    check(not args.output.exists(), 'New destination required')
    with TemporaryDirectory(dir=args.output.parent) as temp:
        folder = Path(temp)/'charts'
        folder.mkdir()
        files = {}
        for name, draw, records in (('retention',retention,grid), ('deletion',deletion,audit),
                                    ('contrasts',contrast_grid,edits)):
            fig = draw(label,records)
            target = folder/(name+'.png')
            fig.savefig(target, dpi=155)
            plt.close(fig)
            files[target.name] = sha(target)
        put(folder/'sources.json', dict(panel=args.panel[1], primary=args.primary[1], geometry=args.geometry[1],
                                        code=sha(Path(__file__)), theme=sha(Path(theme.__file__)), inputs=label,
                                        fonts=theme.FONT, files=files))
        folder.rename(args.output)
    print(sha(args.output/'sources.json'), label)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('panel','primary','geometry'):
        parser.add_argument('--'+name, nargs=2, metavar=('DIR','SHA256'), required=True)
    for name in ('fonts','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    render(parser.parse_args())

"""Tabulate existing results under comparable endpoints. No fitting, resampling or GPU work."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from itertools import chain
import math

X = Path(__file__).resolve().parents[1]
OV = X/'results/overview'
DS = ('VisA','MVTec','KSDD2')
MAIN = DS[:2]
NUM = ('micro','fp','tp','AUROC','AP')
FAMILY = {
    'P47':('dual_scale','变动异常权重'),
    'P48':('suppression_mixture','抑制方式'),
    'P49':('low_crossing','低侧动作'),
    'P50':('tail_width','风险形状与宽度'),
    'P52':('coverage_choice','集中侧择覆盖'),
    'P53':('normal_switch','低侧切换'),
    'P54':('prefix_boundary','扫描换位步数'),
    'P55':('joint_switch','低高侧组合'),
    'P56':('policy_range','换风险与主门'),
    'P57':('peak_balance','次高格优先'),
    'P58':('linked_concentration','两侧集中度'),
    'P59':('conditional_prefix','按背景查前缀'),
    'P61':('peak_prefix','次高格与前缀'),
    'P62':('third_peak','第三格的权重'),
}
SPECIAL = ('D','PatchCore224','AnomalyDINO672')
SOURCE = ('E006','F155','P5','P17','P19','P25')
CUTS = (64,219,231,287,347,418)


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def same(left,right):
    if not all(math.isclose(left[k],right[k],rel_tol=0,abs_tol=1e-13) for k in NUM):
        raise ValueError((left,right))


def table(path,data,verify):
    import io
    b=io.StringIO(newline='')
    writer=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for r in data for k in r)),lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
    publish(path,b.getvalue(),verify)


def publish(path,text,verify):
    content=text.encode('utf-8')
    if not verify and not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb')as f:f.write(content)
    if path.read_bytes()!=content:
        raise ValueError('changed table '+str(path))
    print(path.name,len(content),flush=True)


def oneline(record):
    return dict(micro=int(float(record['micro_tp'])),fp=int(float(record['fp'])),tp=int(float(record['tp'])),
                AUROC=float(record['auroc']),AP=float(record['ap']))


def passes(d,a,b):
    if d=='KSDD2':
        if a['AP']!=b['AP'] and abs(a['AP']-b['AP']) < 1e-12:
            raise ValueError('require tie-aware AP comparison')
        return a['AP']>b['AP']
    return a['micro']>b['micro'] and a['fp']<=b['fp'] and a['AUROC']+1.e-14>=b['AUROC']


def endpoint_score(path):
    data=rows(path)
    return {r['arm']: {k:(int if k in NUM[:3] else float)(r[k])for k in NUM} for r in data}


def joined():
    book={};cohort={}
    rows_64=rows(X.parent/'results/comparison.csv')
    controls=rows(X/'pressure/results/grid/controls.csv')
    library=rows(OV/'choice/endpoints.csv')
    anchors=tuple(r['arm'] for r in controls if r['dataset']=='VisA')
    extra=tuple(r['arm']for r in library if r['dataset']=='VisA' and r['kind']=='static')
    choices=tuple(r['arm']for r in library if r['dataset']=='VisA' and r['kind']=='P61')
    assert len(set(anchors+extra+choices))==34 and len(anchors)==24 and len(extra)==6
    for d in DS:
        defs=[rows(X/k/'results/evaluation'/d/'quality.csv') for k in ('spatial_coverage','residual_scale')]
        a,b=defs
        assert len(a)==347 and len(b)==302
        for left,right in zip(a[:231],b[:231],strict=True):
            assert left['arm']==right['arm']
            same(oneline(left),oneline(right))
        data=a+b[231:]
        names=tuple(v['arm'] for v in data)
        if d==DS[0]:canonical=names
        assert names==canonical and len(set(canonical))==418
        by={r['arm']:oneline(r)for r in data}
        for r in chain(rows_64,controls):
            if r['dataset']==d:same(oneline(r),by[r['arm']])
        for i,row in enumerate(data):
            assert row['category']=='ALL' and row['dataset']==d
            cohort[row['arm']]=next(k for k,n in zip(SOURCE,CUTS)if i<n)
        for row in library:
            if row['dataset']!=d:continue
            a={k:(int if k in NUM[:3]else float)(row[k])for k in NUM}
            arm=row['arm']
            if arm not in choices:same(a,by[arm])
            else:by[arm]=a
        book[d]=by
    valid=tuple(k for k in canonical if k not in SPECIAL)
    panels={'AP192':('AP192',),'max24':anchors,'max30':anchors+extra,'fixed415':valid}
    return book,cohort,panels,choices


def wide_rows(book,cohort,panels,choices):
    out=[]
    for arm in (*cohort,*choices):
        kind='route' if arm in choices else ('uncompressed' if arm=='D' else 'expert' if arm in SPECIAL else 'fixed')
        info=dict(arm=arm,stage=cohort.get(arm,'P61'),kind=kind,
                  rows='' if kind=='expert'else 576 if kind=='uncompressed'else 192,
                  control24=int(arm in panels['max24']),extra6=int(arm in panels['max30'][24:]))
        for d in DS:
            v=book[d][arm]
            for k in NUM:info[d+'_'+k]=v[k]
        for name,ids in panels.items():
            cond=[sum(passes(d,book[d][arm],book[d][ref])for ref in ids) for d in DS]
            for d,n in zip(DS,cond):info[d+'_beats_'+name]=n if kind in ('fixed','route')else ''
            info['all_'+name]=int(min(cond)==len(ids))if kind in ('fixed','route')else ''
        out.append(info)
    return out


def edges(book,panels):
    out=[]
    for tag,arms in panels.items():
        for d in DS:
            for k in NUM:
                value=(min if k=='fp'else max)(book[d][a][k]for a in arms)
                winners=[a for a in arms if book[d][a][k]==value]
                delta=book[d]['160510'][k]-value
                out.append(dict(panel=tag,dataset=d,metric=k,criterion=int(k in
                  (('micro','fp','AUROC')if d in MAIN else ('AP',))),reference=value,holders=' '.join(winners),
                  value=book[d]['160510'][k],delta=delta))
    return out


def scopes():
    rows_out=[];reps=[]
    for k,question in [('P35','早期双门'),('P43','混合风险')]:
        path=X/'fixed_static/results'/(k+'_subsets.csv')
        subset={r['mask']:r for r in rows(path)if r['sample']=='all'}
        v,u=subset['0'],subset['63']
        rows_out.append(dict(stage='P46·'+k,question=question,domain='selected',positions=v['positions'],
          raw='',complete=v['complete_positions'],distinct=v['complete_scores'],primary_over=v['strict_positions'],
          public_over=u['strict_positions'],public_distinct=u['strict_scores'],strong=u['strict_strong_positions'],
          primary_peak=v['min_high'],public_peak=u['min_high'],primary_id='',public_id='',ties='',
          source=str(path.relative_to(X))))
    for stage,(folder,question) in FAMILY.items():
        parent=X/folder/'results'
        path=parent/'comparison/panels.csv'
        records=rows(path)
        v=next(r for r in records if r['scope']=='deployable' and r['family']=='all')
        group=next(r for r in rows(parent/'paired'/('panels.csv' if stage=='P47'else 'scopes.csv'))
                   if r['group']=='all' and r.get('scope','deployable')=='deployable')
        assert all(v[k]==group[w] for k,w in [('complete','positions'),('complete','spare_iso_omit'),
              ('distinct','distinct'),('primary_peak','best_min'),('primary_over','strict')])
        rows_out.append(dict(stage=stage,question=question,domain='scanned',positions=group['states'],raw=group['raw'],
              complete=v['complete'],distinct=v['distinct'],primary_over=v['primary_over'],
              public_over=v['public_over'],public_distinct=v['distinct_public'],strong=v['public_strong'],
              primary_peak=v['primary_peak'],public_peak=v['public_peak'],primary_id=v['primary_id'],
              public_id=v['public_id'],ties=v['public_ties'],source=str(path.relative_to(X))))
        candidates={a['position']:a for a in rows(path.with_name('representatives.csv'))if a['scope']=='deployable'}
        for spec in ('primary','public'):
            item=candidates[v[spec+'_id']]
            assert item['minimum']==(v['primary_peak']if spec=='primary'else v['primary_at_public'])
            assert item['public_min']==(v['public_peak']if spec=='public'else v['public_at_primary'])
            assert min(int(item[d+'_best24'])for d in DS)==int(item['minimum'])
            assert min(int(item[d+'_public'])for d in DS)==int(item['public_min'])
            reps.append(dict(stage=stage,selection=spec,question=question,
                             source=str(path.with_name('representatives.csv').relative_to(X)),**item))
    for key in ('primary_peak','public_peak'):
        assert max(rows_out,key=lambda r:int(r[key]))['stage']=='P61'
    return rows_out,reps


def static_markdown(book,counts):
    cells=['# 固定端点与推荐点的三库明细','',
      '[总览](README.md) · [压缩对照与配对区间](COMPARISON.md) · [全部字段 CSV](results/overview/fixed.csv) · [读表方法](RUNBOOK.md)','',
      '每格依次为微小检出 / 误报 / 总检出，随后是宏 AUROC 和 AP（%）。VisA 分母为 722 / 962 / 1,200，MVTec 为 123 / 467 / 1,258，KSDD2 为 8 / 894 / 110。微小图是异常图的子集。末列按前两库微小检出更多、误报不增、宏 AUROC 不降及 KSDD2 AP 更高，要求同一方法在三库全过。总计 418 个固定端点，其中 415 个为 192 行压缩，另有一个未压缩和两个直接视觉专家。另列 P61 四个代表点，不计入 418。各行是配置名，复用或结果相同的行仍保留。','',
      ' · '.join(f'[{s}](#{s.lower()})'for s in ('P61',*SOURCE)),'']
    for stage in ('P61',*SOURCE):
        group=[a for a in counts if a['stage']==stage]
        cells.extend([f'## {stage}','','| 配置 | VisA | MVTec | KSDD2 | 胜 AP192 / 24 |',
                      '|---|---:|---:|---:|---:|'])
        for row in group:
            k=row['arm']
            fields=[]
            for d in DS:
                x=book[d][k]
                fields.append(f"{x['micro']} / {x['fp']} / {x['tp']} · {100*x['AUROC']:.2f} · {100*x['AP']:.2f}")
            if row['kind'] in ('route','fixed'):
                passed=' / '.join('是' if row['all_'+n]else '否'for n in ('AP192','max24'))
            else:passed='原长' if k=='D' else '直接评分'
            cells.append('| '+' | '.join([f'`{k}`',*fields,passed])+' |')
        cells.append('')
    return '\n'.join(cells)+'\n'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OV)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--panels-only',action='store_true')
    args=p.parse_args()
    panel,peaks=scopes()
    table(args.out/'panels.csv',panel,args.verify)
    table(args.out/'peaks.csv',peaks,args.verify)
    if args.panels_only:return
    book,cohort,panels,choices=joined()
    wide=wide_rows(book,cohort,panels,choices)
    table(args.out/'fixed.csv',wide,args.verify)
    envelope=edges(book,panels)
    table(args.out/'envelopes.csv',envelope,args.verify)
    publish((X if args.out==OV else args.out)/'STATIC.md',static_markdown(book,wide),args.verify)
    print('Fixed',Counter(r['stage']for r in wide))
    print('AP192',[(r['stage'],r['arm'])for r in wide if r['all_AP192']])
    print('strict fixed',[(r['arm'],*[r[d+'_beats_fixed415']for d in DS])for r in wide if r['stage']=='P61'])
    for r in envelope:
        if r['criterion'] and r['panel']=='fixed415':print(r)


if __name__=='__main__':
    main()

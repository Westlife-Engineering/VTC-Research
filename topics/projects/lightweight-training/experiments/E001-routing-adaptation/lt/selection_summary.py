"""Cross-check G1 nominal tiny and training-size groups while keeping identical positives."""
from collections import defaultdict
import csv

from .records import EXP, ROOT, read, digest
from .selection_audit import effect, state, PAIRS

RUN = 'selection-audit-20261227T225706Z-gpu41-a5b07191-5606-4a69-9e39-5aae1b8104ce'
SHA = 'ef3a3197f96772eaf81b61bb05cedab236143bf4b17617f5972c10fb61892406'
METRICS = ('alarm','loc','type','singles','forced_loc','forced_type','forced_both','loc_response')


def run(d):
    assert digest(d/'summary.json')==SHA
    summary=read(d/'summary.json')
    assert all(digest(d/p)==h for p,h in summary['outputs'].items())
    groups={}
    def read_csv(name):
        with (d/name).open() as f:
            return list(csv.DictReader(f))
    points=defaultdict(dict)
    answers=defaultdict(dict)
    for row in read_csv('footprints.csv'):
        g=row['group']
        key=(int(row['k']),row['route'])
        info=dict(group_id=g,category=row['product'],pixels=int(row['mask_pixels']))
        assert groups.setdefault(g,info)==info and g not in points[key]
        points[key][g]={k:float(row[k]) for k in ('hit','mass','near_mass','ring')}
    assert len(groups)==192
    for row in read_csv('outcomes.csv'):
        if row['visibility']!='visible':
            continue
        key=int(row['k']),row['adapter'],row['route']
        g=row['group']
        assert g not in answers[key] and g in groups and all(row[m] in ('True','False') for m in METRICS)
        answers[key][g]={m:row[m]=='True' for m in METRICS}
    assert all(set(groups)==set(v) for v in [*points.values(),*answers.values()])
    tab=defaultdict(list)
    for label,predicate in [('training_size',lambda p:0<p<=1048),('tiny',lambda p:0<p*400<1024**2),
                             ('visible',lambda p:True)]:
        rows=[r for r in groups.values() if predicate(r['pixels'])]
        for k in [16,64]:
            for route,base in PAIRS:
                a,b=points[k,base],points[k,route]
                states={g:state(a[g],b[g]) for g in groups}
                meta=dict(panel='pooled',k=k,route=route,base=base,subset=label)
                effect(tab,dict(**meta,adapter='layout'),rows,a,b,states,['hit','mass','near_mass'],2000,20261228)
                if route!='innovation':
                    continue
                for ad in sorted({ad for size,ad,r in answers if size==k}):
                    effect(tab,dict(**meta,adapter=ad),rows,answers[k,ad,base],answers[k,ad,route],
                           states,list(METRICS),2000,20261228)

    def idx(v):
        return tuple(str(v[k]) for k in ('k','route','base','subset','adapter','metric'))
    prior={idx(v):v for v in read_csv('effects.csv') if v['panel']=='pooled'}
    for v in tab['effects']:
        if v['subset']!='training_size':
            before=prior[idx(v)]
            for key in ('before','after','lo','hi','up','down','up_new','down_lost'):
                assert abs(float(v[key])-float(before[key]))<1e-8
    return tab['effects']


if __name__=='__main__':
    table=run(ROOT/'scores'/RUN)
    p=EXP/'results/coverage.csv'
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(table)
    print(len(table),digest(p))

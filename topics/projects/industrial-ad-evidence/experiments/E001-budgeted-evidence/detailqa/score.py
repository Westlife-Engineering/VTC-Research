"""MS01 paired replay and component diagnostics, pooled only over disjoint query groups."""
from collections import defaultdict,Counter
import math,csv
from pathlib import Path
from statistics import mean,median
import runpy,sys
from common import expired,read_jsonl,parent_file,save
from multitask.grade import ALL,TASK,item,verify_selection
from multitask.panel import panel,key
from multitask.release import SOURCES
from scorecard import parents,read,table

ARMS=('mean','mean2','repeated','centered','reversed','misplaced','same_coords')
EDGES=(('mean','mean2'),('mean','same_coords'),('same_coords','repeated'),
       ('mean','repeated'),('repeated','centered'),('centered','mean2'),
       ('centered','reversed'),('centered','misplaced'),('mean2','reversed'),
       ('mean2','misplaced'),('reversed','misplaced'),('mean2','repeated'))
STATS=('center_error','rms','energy','amp_diff','max_center_drift')

def expected():
    # Two anchors per block. Flatten by dense row order, including for repeated positions.
    g=[28*y+2*x for y in range(7) for x in range(7)]
    slots=sorted((p+d,p) for p in g for d in
                 (0,1 if (p//28+p%14//2)%2 else 14))
    return g,[p for p,_ in slots],[u for _,u in slots]

def verify_perm(p):
    assert len(p)==49 and sorted(p)==list(range(49))
    visited=set()
    sizes=[]
    for i in range(49):
        if i in visited:continue
        j=i;n=0
        while j not in visited:
            visited.add(j);n+=1;j=p[j]
        assert j==i
        sizes.append(n)
    assert sorted(sizes)==[2]*23+[3]

def verify_arm(d,q,token,decoder=None):
    assert len(d['answers'])==len(q)
    for x in d['answers']:
        if decoder is not None:
            assert decoder.decode(x['tokens'],skip_special_tokens=True)==x['raw']
        assert len(x['scores'])==5 and all(map(math.isfinite,x['scores']))
        assert 0<=x['mass']<=1.00001 and 0<len(x['tokens'])<=8
        assert not set(x['tokens'][:-1])&{151643,151645}
        assert ((x['stop']=='cap' and len(x['tokens'])==8 and x['tokens'][-1] not in (151643,151645))
                or (x['stop']=='eos' and x['tokens'][-1] in (151643,151645)))
        if x['tokens'][0] in token:
            assert x['scores'][token.index(x['tokens'][0])]==max(x['scores'])

def part(run,mf,mk,decoder=None):
    h=read(run)
    assert h['panel']==parents()[0] and h['reference']==parents()[2]
    assert h['inputs'][:4]==parents()[:4] and h['part'] in ('pilot','rest') and h['src']=='0123'
    assert h['arms']==list(ARMS) and h['model']=='7B' and h['side']==392 and h['cap']==8
    f=read(mf)
    assert f['part']==h['part'] and f['panel']==h['panel'] and f['tokens']==h['tokens']==read(h['reference'])['tokens']
    checks={w['name']:w for w in h['checks']}
    assert set(checks)==set(ARMS)
    assert len({checks[a]['pos'] for a in ARMS if a not in ('mean','same_coords')})==1
    assert len({w['pos'] for w in checks.values()})==3
    rows=panel(h['panel'],h['part'])
    data=read_jsonl(parent_file(run,'contrast.jsonl'))
    old=read_jsonl(parent_file(mf,'answers.jsonl'))
    assert len(rows)==h['n']==len(data)==len(old)
    assert sum(len(x['questions']) for x in rows)==h['questions']
    g,t,s=expected()
    stats=[];qs=[]
    for row,u,d in zip(rows,old,data,strict=True):
        expired()
        z=mk[row['id']]
        assert row['id']==d['id']==u['id']==z['id']
        assert d['image']==u['image']==row['sha256'] and u['normal']==row['reference_sha256']
        assert all(d[k]==u[k]==z[k] for k in ['visual','questions','template'])
        assert u['refvis']==z['refvis'] and u['text']==z['text']
        verify_selection(u)
        q=row['questions'];arms=d['arms']
        assert [x['id'] for x in q]==d['questions'] and len(d['template'])==len(q)
        assert set(arms)==set(ARMS)
        for a in ARMS:
            m=arms[a]
            assert m['selected']==(g if a=='mean' else s if a=='same_coords' else t)
            verify_arm(m,q,h['tokens'],decoder)
        assert arms['mean']==u['arms']['mean'] and arms['mean2']==z['arms']['mean2']
        assert arms['same_coords']['content']==arms['repeated']['content']
        b=d['stats'];verify_perm(b['permutation'])
        assert all(0<=b[k] and math.isfinite(b[k]) for k in STATS)
        info=dict(part=h['part'],source=row['source'],status=row['status'],id=row['id'])
        def distance(i,j):return abs(i//7-j//7)+abs(i%7-j%7)
        steps=[distance(i,j) for i,j in enumerate(b['permutation'])]
        stats.append(dict(**info,**{k:b[k] for k in STATS},axis_changed=sum(z%2 for z in steps),
                          one_step=sum(z==1 for z in steps),city_distance=mean(steps)))
        for j,w in enumerate(q):
            task=TASK[w['task']]
            if task=='ad':task+='.bad' if row['status']=='abnormal' else '.good'
            by={}
            for a,m in arms.items():
                v=m['answers'][j]
                by[a]=dict(**item(w,v,h['tokens']),tokens=len(v['tokens']))
            qs.append(dict(**info,unit=key(row),qid=w['id'],task=task,text=u['text'][j],by=by))
    return stats,qs

def transition(g,a,b):
    pairs=[(r['by'][a],r['by'][b]) for r in g]
    per=defaultdict(list)
    for r,(x,y) in zip(g,pairs,strict=True):
        per[r['id']].append(y['hit']-x['hit'])
    return dict(base=a,to=b,n=len(pairs),images=len(per),
          switch=sum(x['resp']!=y['resp'] for x,y in pairs),
          gain=sum(x['hit']<y['hit'] for x,y in pairs),loss=sum(x['hit']>y['hit'] for x,y in pairs),
          plus=sum(sum(v)>0 for v in per.values()),minus=sum(sum(v)<0 for v in per.values()),
          both=sum(1 in v and -1 in v for v in per.values()),
          delta=mean(y['margin']-x['margin'] for x,y in pairs))

def summarize(g,a):
    per=defaultdict(list)
    for r in g:per[r['id']].append(r['by'][a]['hit'])
    y=[r['by'][a] for r in g]
    return dict(arm=a,n=len(g),images=len(per),correct=sum(t['hit'] for t in y),
        complete=sum(all(v) for v in per.values()),macro=mean(mean(v) for v in per.values()),
        margin=mean(t['margin'] for t in y),**{k:sum(t[k] for t in y)
        for k in ('valid','strict','tie','limit','tokens')},visual=len(g)*(49 if a=='mean' else 98),text=sum(t['text'] for t in g))

def overlap(g,a):
    counts=Counter((x['by']['mean']['hit'],x['by']['mean2']['hit'],x['by'][a]['hit']) for x in g)
    return dict(arm=a,n=len(g),**{f'h{i}{j}{k}':counts[i,j,k] for i in (0,1) for j in (0,1) for k in (0,1)})

def matrix(rows):
    # Classify each change using both axes: 49 -> 98, then reversed / misplaced result.
    freq=Counter(tuple(r['by'][a]['hit'] for a in ('mean','mean2','reversed','misplaced')) for r in rows)
    return [dict(mean=i,mean2=j,n=sum(freq[i,j,k,l] for k in (0,1) for l in (0,1)),
                 both=freq[i,j,1,1],neither=freq[i,j,0,0],
                 reversed_only=freq[i,j,1,0],misplaced_only=freq[i,j,0,1])
            for i in (0,1) for j in (0,1)]

def check_union(p,runs):
    from transformers import AutoProcessor
    from contrast.assets import directory
    from contrast.standalone import check_files
    src=[read(run,'source.json') for run in runs]
    for name in ('detailqa/separate.py','engine.py','contrast/language.py','multitask/vqa.py',
                 'multitask/panel.py','multitask/precision.py','multitask/read.py','revisitqa/anchor.py'):
        assert src[0][name]==src[1][name]
    check_files(read(p[1])['source'],'7B')
    decoder=AutoProcessor.from_pretrained(directory('7B'),local_files_only=True,use_fast=False).tokenizer
    assert [decoder.encode(i,add_special_tokens=False)[0] for i in 'ABCDE']==read(runs[0])['tokens']
    return decoder

def main():
    test=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_detailqa.py'))
    cases=[name for name in test if name.startswith('test_')]
    assert cases
    for k in cases:test[k]()
    mode=sys.argv[1]
    assert mode in ('pilot','union')
    p=parents()
    meta=read(p[2]); mf=read(p[3])['inputs']
    assert meta['records']==mf and meta['model']=='7B'
    mk={v['id']:v for v in read_jsonl(parent_file(p[2],'answers.jsonl'))}
    assert len(mk)==144
    runs=p[4:5] if mode=='pilot' else p[4:6]
    decoder=check_union(p,runs) if mode=='union' else None
    stats=[];qs=[]
    for i,r in enumerate(runs):
        assert read(r)['part']==('pilot','rest')[i]
        z,h=part(r,mf[i],mk,decoder)
        stats.extend(z);qs.extend(h)
    assert len({r['id'] for r in stats})==len(stats)==len({r['unit'] for r in qs})
    assert len({r['qid'] for r in qs})==len(qs)==(119 if mode=='pilot' else 712)
    groups={'all':qs}
    for axis,values in [('part',('pilot','rest')),('status',('abnormal','normal')),('source',SOURCES),('task',ALL)]:
        for v in values:
            u=[r for r in qs if r[axis]==v]
            if u:groups[v]=u
    groups['non_ad']=[r for r in qs if not r['task'].startswith('ad.')]
    for part_name in ('pilot','rest'):
        if part_name not in groups:continue
        for v in [*SOURCES,*ALL,'abnormal','normal']:
            g=[x for x in groups[v] if x['part']==part_name]
            if g:groups[part_name+'.'+v]=g
    hits=[];moves=[];counter=[];scores=[];patterns=[]
    for k,g in groups.items():
        patterns.extend(dict(group=k,**row) for row in matrix(g))
        hits.append(dict(group=k,n=len(g),**{a:sum(r['by'][a]['hit'] for r in g) for a in ARMS}))
        for a in ARMS:
            scores.append(dict(group=k,**summarize(g,a)))
            counter.append(dict(group=k,**overlap(g,a)))
        moves.extend(dict(group=k,**transition(g,a,b)) for a,b in EDGES)
    diag=[dict(field=k,minimum=min(r[k] for r in stats),avg=mean(r[k] for r in stats),
            med=median(r[k] for r in stats),maximum=max(r[k] for r in stats)) for k in (*STATS,'axis_changed','one_step','city_distance')]
    records=[dict(qid=r['qid'],task=r['task'],**{a:r['by'][a]['hit'] for a in ARMS}) for r in qs]
    if mode=='union':
        with parent_file(p[6],'observations.csv').open() as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in t.items()} for t in records[:119]]
        assert read(p[6])['inputs'][:5]==p[:5]
        assert {x['qid'] for x in qs}=={qid for z in mk.values() for qid in z['questions']}
    table('observations.csv',records)
    table('patterns.csv',patterns)
    repeated=Counter((x['id'],x['task']) for x in qs)
    for name,data in [('hits',hits),('moves',moves),('overlap',counter),('scores',scores),('diagnostics',diag),('components',stats)]:
        table(name+'.csv',data)
    save('summary.json',dict(inputs=p,runs=runs,n=len(stats),questions=len(qs),mode=mode,tests=cases,
         anchors_replayed=2*len(qs),decoded=7*len(qs) if decoder else 0,
         extra_same_task=len(qs)-len(repeated),max_same_task=max(repeated.values()),correct=hits[0],model='7B'))
if __name__=='__main__':main()

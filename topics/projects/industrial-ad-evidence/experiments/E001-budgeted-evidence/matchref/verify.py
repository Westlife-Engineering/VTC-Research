"""OL01. Replay exact OF image digests; no model calls."""
import csv
from collections import defaultdict
import numpy as np
from amend.design import parse
from amend.panel import SETS
from amend.period import strip_dot
from amend.score import join
from common import parent_file,read_jsonl
from matchref.design import ARMS,NULL,SIZE,orientation,widths,design,prompts
from matchref.freeze import restore
from matchref.measure import letter,match
from scorecard import read

def external(ids):
    # Verified OF01a raw generations. Never resolve reference ties by likelihood or order.
    ref,of0,of1=ids
    h=read(ref)
    assert h['inputs'][1:3]==[of0,of1]
    model,items,_=join(h['inputs'])
    assert model=='7B'
    fields={}
    for c,n,code,answers,_ in items:
        fields[c,n,code]={}
        for arm in ('full','mean'):
            a=answers[arm]
            def value(k):
                return parse(k,dict(a[k],raw=strip_dot(a[k]['raw'])))
            fields[c,n,code][arm]=[[value(word+str(j)) for j in (0,1)] for word in ('kind','where')]
    with parent_file(ref,'format.csv').open() as f:
        for t in csv.DictReader(f):
            if t['task'] in ('kind','where') and t['arm'] in ('full','mean'):
                j=int(t['task']=='where')
                hits=sum(x==(s&1 if j else s>>1) for (_,_,s),v in fields.items() for x in v[t['arm']][j])
                assert hits==int(t['hit'])
    info={}
    for r in (of0,of1):
        for d in read_jsonl(parent_file(r,'edits.jsonl')):
            info[d['ticket']]=dict(image=d['image'],repair=d['repair'],
                                content={k:d['arms'][k]['content'] for k in ('full','mean')})
    assert len(info)==len(fields)==72
    return fields,info

def ext_answers(fields,g,t,arm):
    images=[fields[g['category'],i,code][arm] for i,code in enumerate([t['code'],*t['refcodes']])]
    return [[match([[a[j][k] for k in orders] for a in images]) for j in range(2)] for orders in ((0,),(1,),(0,1))]

def verify(panel,of,uid,fields,info):
    h=read(uid)
    fold=h['fold']
    assert h['inputs'][0]==panel and read(panel)['inputs'][0]==of
    assert h['model']=='7B' and h['n']==96 and h['cap']==8 and h['calls']-sum(t.get('native',False) for t in h['checks']) in (528,1056)
    assert h['side']==392 and len(h['checks'])==14
    groups,truth=design(restore(of,'labels'))
    assert groups==restore(panel,'groups') and truth==restore(panel,'targets')
    groups=[g for g in groups if g['fold']==fold]
    truth={(t['group'],t['ticket']):t for t in truth}
    evidence=read(uid,'evidence.json')
    selected={k for g in groups for k in g['targets']+g['refs']}
    assert evidence=={k:info[k] for k in selected}
    xs=restore(uid,'triples')
    assert len(xs)==96
    it=iter(xs)
    rows=[];audit={};copies={};ctrl={};work=defaultdict(list)
    for g in groups:
        c=g['category']
        assert read(panel)['prompts'][c]==prompts(c)
        for i,query in enumerate(g['targets']):
            cases=[next(it),next(it)]
            t=truth[g['group'],query]
            for j,d in enumerate(cases):
                assert (d['group'],d['query'],d['order'],tuple(d['refs']))==(g['group'],query,j,orientation(g,j))
                assert set(d['arms'])==(set(ARMS)|set(NULL) if not i else set(ARMS))
                for k,b in d['arms'].items():
                    if k in NULL:
                        ctrl[k,j]=b
                        if k=='blind':assert copies.setdefault(c,b)==b
                    w=tuple(SIZE[l] for l in widths(k,j))
                    assert tuple(b['widths'])==w and len(b['sig'])==len(b['answers'])==2
                    assert b['sig']==audit.setdefault((c,w),b['sig'])
                    for a,s in zip(b['answers'],b['sig']):
                        assert s['text']+sum(w)==s['total']
                        assert len(a['scores'])==2 and np.isfinite(a['scores']).all() and 0<len(a['tokens'])<=8
                        work[k].append((sum(w),s['text'],s['total'],len(a['tokens']),a['stop']=='cap'))
            for arm in (*ARMS,*NULL):
                answers=[(ctrl[arm,j] if arm in NULL else d['arms'][arm])['answers'] for j,d in enumerate(cases)]
                def pred(period):
                    def ph(a,j):
                        p=letter(a,period)
                        return p^j if p>=0 else -1
                    return [[ph(a,j) for a in ans] for j,ans in enumerate(answers)]
                margin=[[(a['scores'][0]-a['scores'][1])*(1-2*j) for a in ans] for j,ans in enumerate(answers)]
                row=dict(group=g['group'],category=c,fold=fold,ticket=query,kind=t['kind'],code=t['code'],
                         gold=t['desired'],arm=arm,raw=pred(False),dot=pred(True),margin=margin)
                if arm in ('full','mean'):row['external']=ext_answers(fields,g,t,arm)
                rows.append(row)
    assert len(rows)==48*7
    workload=[]
    for k,a in work.items():
        v=np.array(a)
        assert v[:,0].min()==v[:,0].max()
        workload.append(dict(fold=fold,arm=k,answers=len(a),visual=int(v[0,0]),text_min=int(v[:,1].min()),
           text_max=int(v[:,1].max()),prefill_min=int(v[:,2].min()),prefill_max=int(v[:,2].max()),
           generated=int(v[:,3].sum()),capped=int(v[:,4].sum())))
    checks=h['checks']
    native=[c for c in checks if c.get('native')]
    qc=dict(fold=fold,images=len(selected),repairs=sum(bool(v['repair']) for v in evidence.values()),
        checks=len(checks),top=sum(c['top'] for c in checks),max_digit=max(c['err'] for c in checks),
        native=len(native),path=sum(c['same_path'] for c in native),
        vis_max=max((c['split_vis_diff'] for c in native),default=None),
        logits_max=max((c['split_logit_diff'] for c in native),default=None))
    return rows,qc,workload

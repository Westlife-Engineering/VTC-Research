"""Verify L1 inputs and quantify shifts vs the unmodified M1 budget pair."""
import csv
import gzip
import json
from collections import defaultdict

import numpy as np

from .records import REGISTER, EXP, ROOT, labels, read, digest


def margin(p):
    opts = p['option_order']
    null = opts.index('No' if p['field']=='vis' else 'no-visible-defect')
    return max(x for j,x in enumerate(p['logits']) if j!=null)-p['logits'][null]


def verified(d, filenames):
    rec = read(REGISTER/(d.name+'.json'))
    assert rec['status']=='passed' and digest(d/'evidence.json')==rec['evidence'][0]['sha256']
    hashes = read(d/'evidence.json')
    for f in filenames:
        assert digest(d/f)==hashes[f]['sha256']
    c=read(d/'config.json')
    assert c['panels']==['dev1','dev2'] and c['slots']==[0] and c['ref_k']==[16]
    assert c['side']==448 and c['taps']==[16] and c.get('micro_eval',4)==4
    for file,h in c['manifests'].items():
        assert digest(file)==h


def collect(adapter, route):
    tag='map' if adapter=='e1_map' else adapter
    names=[f'M1-{i}-{tag}-0' for i in [16,64]]+[f'L1-{adapter}-{route}-{j}' for j in [0,1]]
    jobs=labels(*names)
    base,layout,cols,modes={}, {}, defaultdict(dict), {}
    for d,key in zip(jobs,['k16','k64',None,None]):
        verified(d,['config.json','pred.jsonl','layouts.jsonl.gz','result.json'])
        assert read(d/'result.json')['weights']==read(jobs[0]/'result.json')['weights']
        seen={}
        with gzip.open(d/'layouts.jsonl.gz','rt') as f:
            for v in map(json.loads,f):
                if v['route'].split('__')[0]!=route:
                    continue
                mode=key or v['route'].split('__')[1]
                vid=v['view_id']
                ref,q=v['slots']
                if mode=='k16':
                    assert vid not in layout
                    layout[vid]=ref,q,v['positions']
                r,b,pos=layout[vid]
                assert ref==r
                m=q.pop('meta')
                if mode=='k16':
                    layout[vid]=ref,q,v['positions']
                elif mode=='repeat4':
                    for attr in ['idx','sources']:
                        assert q[attr]==[x for x in b[attr] for _ in range(4)]
                elif mode!='k64':
                    assert q==b and v['positions']==pos
                if mode not in ['native','k64','k16']:
                    assert m['multiplicity']['policy']==mode
                assert v['id'] not in seen
                seen[v['id']]=vid,mode
        with (d/'pred.jsonl').open() as f:
            for p in map(json.loads,f):
                if p['route'].split('__')[0]!=route:
                    continue
                mode=key or p['route'].split('__')[1]
                assert seen[p['layout_id']]==(p['view_id'],mode)
                assert p['kq']==(64 if mode in ('repeat4','k64') else 16) and p['kr']==[16]
                qid=p['question_id']
                if mode=='k16':
                    base[qid]=p
                prior=base[qid]
                assert p['length']-prior['length']==p['kq']-16
                assert all(prior[k]==p[k] for k in ['view_id','support_view_ids','prompt_sha256','field','option_order','target'])
                assert qid not in cols[mode]
                cols[mode][qid]=p
                modes[mode]=d.name
    assert len(layout)==384 and len(base)==1536 and len(cols)==(13 if route=='wide' else 12)
    assert all(list(x)==list(base) for x in cols.values())
    return cols,modes


def table(adapter,route):
    cols,modes=collect(adapter,route)
    for panel in ('dev1','dev2'):
        with (ROOT/'manifests'/f'{panel}.jsonl').open() as f:
            rows=list(map(json.loads,f))
        for field in ('vis','type','loc','binding'):
            keys=[r['questions'][field]['question_id'] for r in rows]
            assert len(set(keys))==192
            def vec(k,fn):
                return np.array([fn(cols[k][q]) for q in keys])
            answer=lambda p:p['first_id']
            z=vec('zero',margin)
            target=vec('k64',margin)
            native=vec('native',margin)
            y=target-vec('k16',margin)
            for k,run in modes.items():
                values=vec(k,margin)
                effect=values-z
                if k in ('k64','k16'):
                    effect=values-vec('k16',margin)
                rho=np.corrcoef(effect,y)[0,1] if effect.std()>0 and y.std()>0 else None
                calls=defaultdict(int)
                for row,q in zip(rows,keys,strict=True):
                    question=row['questions'][field]
                    response=question['option_ids'].get(cols[k][q]['pred'])
                    if response and response not in ('No','no-visible-defect'):
                        calls[row['visibility']]+=1
                yield dict(panel=panel,adapter=adapter,route=route,field=field,mode=k,n=len(keys),
                           alarm_visible=calls['visible'],alarm_normal=calls['normal'],
                           alarm_invisible=calls['invisible'],
                           mean=round(values.mean(),6),shift=round(effect.mean(),6),
                           sd=round(effect.std(),6),k64_shift=round(y.mean(),6),
                           corr='' if rho is None else round(rho,6),
                           mae_to_k64=round(np.abs(values-target).mean(),6),
                           changes_vs_zero=int((vec(k,answer)!=vec('zero',answer)).sum()),
                           changes_vs_native=int((vec(k,answer)!=vec('native',answer)).sum()),
                           changes_vs_k64=int((vec(k,answer)!=vec('k64',answer)).sum()),
                           max_abs_vs_native=round(np.abs(values-native).max(),6),
                           run=run,k16_run=modes['k16'],k64_run=modes['k64'],zero_run=modes['zero'])


if __name__=='__main__':
    output=[x for a in ['m512','e1_map'] for r in ['wide','merge_mix'] for x in table(a,r)]
    path=EXP/'results/mass_audit.csv'
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(output)
    print(path,len(output),digest(path))

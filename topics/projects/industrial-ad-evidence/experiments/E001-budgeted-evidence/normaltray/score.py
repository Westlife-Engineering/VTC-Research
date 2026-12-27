"""OH01. Audit independent batch replays, frozen masks, actual answers and paired margins."""
from pathlib import Path
import runpy
import numpy as np
from common import save,parent_file,sha
from normaltray.measure import layouts,assemble,yellow
from normaltray.panel import inputs,load
from normaltray.rule import freeze
from scorecard import parents,read,table
from targetpoint.layout import PROMPT

def suite():
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_normaltray.py'))
    names=[k for k in tests if k.startswith('test_')]
    assert len(names)==3
    for k in names:tests[k]()
    return names

def avg(totals,idx):
    return {k:round(float(v[idx].mean()),8) for k,v in totals.items()}

def audit(panel,rid,key):
    h=read(rid)
    src=inputs(panel,key)
    rows=load(rid,'answers')
    assert h['inputs'][0]==panel and h['mode']==key and h['prompt']==PROMPT
    assert len(rows)==len(src)==h['n'] and h['calls']==2*len(src)
    assert h['tokens']==list(range(15,25)) and h['words']==list('0123456789')
    assert len(h['checks'])==2 and h['checks'][0]['native']
    arms=('full16','mean4')
    gen=[]
    for q,r in zip(src,rows,strict=True):
        assert r['ticket']==q['ticket'] and r['sha256']==q['sha256']
        assert ('texture' in r)==(key=='fit')
        for j,k in enumerate(arms):
            a=r[k]
            assert a['text']==37 and a['rows']==[16,4][j] and len(a['answers'])==15
            assert a['template']==h['checks'][j]['template']
            gen.extend(len(u['tokens']) for u in a['answers'])
    checks=h['checks']
    return rows,dict(phase=key,trays=len(src),greedy=len(gen),shortest=min(gen),longest=max(gen),
                     max_diff=max(c['diff'] for c in checks),max_digit=max(c['pair'] for c in checks),
                     top=sum(c['top_match'] for c in checks),native=sum(c['native'] for c in checks),
                     repair=sum(bool(v) for r in rows for v in r['repairs']))

def main():
    names=suite()
    ids=parents()
    panel,fit,run=ids[:3]
    a,b=read(fit),read(run)
    assert b['inputs'][:3]==a['inputs'][:2]+[fit] and a['plan']==b['plan']==sha(parent_file(fit,'plan.json').read_bytes())
    u,t=audit(panel,fit,'fit')
    plan=read(fit,'plan.json')
    assert freeze(u)==plan
    v,o=audit(panel,run,'queries')
    assert {r['sha256'] for r in u}.isdisjoint({r['sha256'] for r in v})
    targets=load(panel,'targets')
    assert [r['ticket'] for r in v]==[r['ticket'] for r in targets]
    masks,bins=layouts(plan)
    norm,out=assemble(v,targets,masks)
    assert len(out)==4
    overview=[];cases=[];positions=[];ranks=[]
    for k,i in bins.items():
        cells=plan['layout'].get(k,[])
        nf=int(masks[i[0]].sum())
        assert (masks[i].sum(1)==nf).all()
        overview.append(dict(policy=k,masks=len(i),fine=nf,visual=60+12*nf,prefill=615+12*nf,
                             **avg(norm,i)))
        if cells:
            positions.append(dict(policy=k,**{f'p{j+1}':x for j,x in enumerate(cells)}))
        for split,stats in out:
            cases.append(dict(policy=k,**split,**avg(stats,i)))
    for k in ('both','empty','double'):
        j=bins[k][0]
        for comp in ['uniform','match_'+k]:
            sel=bins[comp]
            def rank(a,b,vec,sign=1):
                x=sign*vec
                ranks.append(dict(policy=k,against=comp,masks=len(sel),scope=a,metric=b,
                    better=int((x[j]>x[sel]).sum()),equal=int((x[j]==x[sel]).sum()),worse=int((x[j]<x[sel]).sum())))
            for key in ('false_cell','false_tray'):rank('normal',key,norm[key],-1)
            for s,d in out:
                if s['split']=='single':
                    for key in ('slot_hit','slot_locate','slot_joint','slot_auc'):
                        rank('single'+str(s['goal']),key,d[key])
    table('checks.csv',[t,o]);table('priorities.csv',positions)
    table('normal.csv',overview);table('yellow.csv',yellow(targets))
    table('scores.csv',cases);table('rank.csv',ranks)
    save('summary.json',dict(inputs=ids,tests=names,n_fit=len(u),n_read=len(v),n_masks=len(masks),
          plan=a['plan'],checks=[t,o]))
if __name__=='__main__':main()

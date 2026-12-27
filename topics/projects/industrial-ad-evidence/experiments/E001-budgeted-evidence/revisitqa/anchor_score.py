"""MK02. Paired-on-query 7B budget ledger; no mixing actual lookup and counterfactual exchange."""
from itertools import product
import csv
import numpy as np
from common import read_jsonl,parent_file,save
from scorecard import read,parents,table
from multitask.grade import item,collect
from revisitqa.study import load,groups


def selected(x,im):
    unit=groups(x['im']) if im else [np.array([i]) for i in range(len(x['im']))]
    strata=groups([(x['src'][j[0]],tuple(sorted(x['task'][j]))) for j in unit])
    ids=x['it'] if im else x['tie']
    use=np.zeros(len(x['im']),bool)
    for g in strata:
        order=sorted(g,key=lambda j:(min(x['large'][unit[j]]),ids[unit[j][0]]))
        for j in order[:int(np.floor(len(g)*.25+.5))]:
            use[unit[j]]=True
    return use


def verify(d,r,z):
    assert r['id']==d['id']==z['id']
    assert all(z[k]==d[k] for k in ('visual','refvis','template','questions','text'))
    g,t=[],[]
    for j,i in product(range(7),repeat=2):
        a=28*j+2*i
        b=((a,a+14),(a+1,a+15)) if (i+j)%2 else ((a,a+1),(a+14,a+15))
        for u,v in b:
            g.append(u)
            t.append(max((u,v),key=lambda k:d['values'][k]))
    for key,inds in [('mean2',g),('local2',t)]:
        assert len(set(inds))==98 and sorted(inds)==z['arms'][key]['selected']
        assert set(d['arms'][key[:-1]]['selected'])<=set(inds)


def main():
    run,mk,origin=parents()[:3]
    meta=read(run)
    data,model=collect(meta['records'])
    assert meta['inputs'][0]==origin and meta['inputs'][2]==mk and model==meta['model']=='7B'
    _,arms=load(origin)
    ans=read_jsonl(parent_file(run,'answers.jsonl'))
    y={k:[] for k in ['mean2','local2','full']}
    toks={k:[] for k in y}
    for z,(r,d,old) in zip(ans,data,strict=True):
        verify(d,r,z)
        for i,q in enumerate(r['questions']):
            for k in y:
                u=(d if k=='full' else z)['arms'][k]['answers'][i]
                y[k].append(item(q,u,meta['tokens'])['hit'])
                toks[k].append(len(u['tokens']))
    hit={k:np.array(v) for k,v in y.items()}
    N=len(hit['full'])
    assert N==712 and all(np.array_equal(x['high'],hit['full']) for x in arms.values())
    with parent_file(mk,'budget.csv').open() as f:
        old={(t['arm'],t['unit'],t['rule']):t for t in csv.DictReader(f) if t['model']=='7B'}
    gates={a:selected(x,False) for a,x in arms.items()}
    assert all(t.sum()==179 for t in gates.values())
    full=hit['full']
    output,parts,swap,anchor=[],[],[],[]
    for a,x in arms.items():
        low=x['low']
        direct=hit[a+'2']
        images=groups(x['im'])
        def complete(arr):
            return sum(int(arr[j].all()) for j in images)
        def log(key,out,vrows,extra,answer,asked,random='',ref=None):
            output.append(dict(arm=a,path=key,n=N,correct=out.sum(),complete=complete(out),upgrade=asked,
                changed_gain=int((out>low).sum()),changed_loss=int((out<low).sum()),
                reference=int(a=='local' if ref is None else ref),image_tokens=vrows,
                text=x['chars'].sum()+extra,repeated_text=extra,generated=answer,
                total_input=x['chars'].sum()+extra+vrows,matched_random=random))
        log('once49',low,49*N,0,x['low_tokens'].sum(),0)
        log('once98',direct,98*N,0,sum(toks[a+'2']),0)
        log('once196',full,196*N,0,sum(toks['full']),0,ref=False)
        for k,j in [('question','small'),('image','small'),('question','gap05')]:
            act=x['gap05'] if j=='gap05' else selected(x,k=='image')
            got=np.where(act,full,low)
            name=k+'-'+j
            check=old[a,k,j]
            assert act.sum()==int(check['cost']) and got.sum()==int(check['end'])
            assert complete(got)==int(check['complete'])
            extra=x['chars'][act].sum()
            assert extra==int(check['extra_text']) and np.sum(got>low)==int(check['gain'])
            log(name,got,49*N+196*act.sum(),extra,x['low_tokens'].sum()+x['high_tokens'][act].sum(),
                act.sum(),low.sum()+float(check['rand_net']))
            for kind,col in [('all',np.repeat('all',N)),('task',x['task']),('source',x['src'])]:
                for key in sorted(set(col)):
                    ix=col==key
                    parts.append(dict(arm=a,path=name,kind=kind,level=key,n=ix.sum(),upgrade=act[ix].sum(),
                       low=low[ix].sum(),direct=direct[ix].sum(),after=got[ix].sum(),full=full[ix].sum(),
                       after_only=(ix&(got>direct)).sum(),direct_only=(ix&(got<direct)).sum(),
                       saved_upgrade=(ix&act&(got>direct)).sum(),lost_upgrade=(ix&act&(got<direct)).sum()))
        for b,mask in gates.items():
            out=np.where(mask,full,low)
            swap.append(dict(arm=a,gate=b,n=N,opened=mask.sum(),overlap=(gates[a]&mask).sum(),start=low.sum(),
                 end=out.sum(),gain=(out>low).sum(),loss=(out<low).sum(),complete=complete(out),
                 extra_other_probe=int(a!=b)*N))
        # One pass at expected 98 visual rows by preassigning a full call with probability 1/3.
        anchor.append(dict(arm=a,n=N,p=1/3,expected_visual=98*N,
                 expected_correct=(2*low.sum()+full.sum())/3,expected_full=N/3))
    for name,d in zip(['ledger','segments','swap','preassign'],[output,parts,swap,anchor]):
        table(name+'.csv',d)
    save('summary.json',dict(inputs=parents(),n=N,model=model,images=len(images),validated=True))


if __name__=='__main__':
    main()

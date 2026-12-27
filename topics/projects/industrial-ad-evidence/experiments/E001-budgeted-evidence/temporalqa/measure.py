"""ON01. Compare answers at fixed ordinal positions across actual interchanges."""
import numpy as np
from temporalqa.design import TASKS

def parse(a,k,period=False):
    x=a['raw'].strip()
    if a['stop']!='eos':return -1
    if k==2:return int(x) if x in ('0','1','2') else -1
    if period and x in ('Yes.','No.'):x=x[:-1]
    return {'Yes':1,'No':0}.get(x,-1)

def extract(ans,truth,period=False):
    pred=np.array([[parse(x,j,period) for j,x in enumerate(v)] for v in ans])
    z=np.array([[a['scores'] for a in v] for v in ans])
    assert z.shape==(len(ans),3,5) and np.isfinite(z).all()
    gold=np.array(truth)
    assert pred.shape==gold.shape and len(gold) in (1,4)
    return dict(pred=pred,gold=gold,margin=z[:,:2,0]-z[:,:2,1])

def ordinary(data):
    a=np.concatenate([d['pred'] for d in data])
    g=np.concatenate([d['gold'] for d in data])
    hit=a==g
    out=dict(presentations=len(a),valid_yn=int((a[:,:2]>=0).sum()),yes=int((a[:,:2]==1).sum()),
             upper=int(hit[:,0].sum()),lower=int(hit[:,1].sum()),hit_yn=int(hit[:,:2].sum()),
             count=int(hit[:,2].sum()),valid_count=int((a[:,2]>=0).sum()),
             both=int(hit[:,:2].all(1).sum()),three=int(hit.all(1).sum()))
    if len(data[0]['gold'])==4:
        out.update(sequences=len(data),all8=int(hit[:,:2].reshape(-1,8).all(1).sum()),
                   all4counts=int(hit[:,2].reshape(-1,4).all(1).sum()))
    return out

def swaps(src):
    assert len(src)==8
    out=[]
    for (inside,outer,within),a in src.items():
        for kind,step in [('within',1),('across',2)]:
            if (within if step==1 else outer):continue
            b=src[inside,outer^(step==2),within^(step==1)]
            changed=inside if step==1 else 1-inside
            flat=1-changed
            assert (a['gold'][np.arange(4)^step]==b['gold']).all()
            assert (a['gold'][:,changed]!=b['gold'][:,changed]).all()
            assert (a['gold'][:,flat]==b['gold'][:,flat]).all()
            assert (np.abs(a['gold'][:,2]-b['gold'][:,2])==1).all()
            orient=2*a['gold'][:,changed]-1
            delta=(a['margin'][:,changed]-b['margin'][:,changed])*orient
            ok=(a['pred']==a['gold'])&(b['pred']==b['gold'])
            turn=(a['pred']!=b['pred'])&(a['pred']>=0)&(b['pred']>=0)
            for j in range(4):
                k=j^step
                if j>=k:continue
                pair=np.array([j,k])
                assert orient[j]==-orient[k]
                z=delta[pair]
                out.append(dict(kind=kind,task=TASKS[changed],sites=2,
                    flipped=int(turn[pair,changed].sum()),both=int(ok[pair,changed].sum()),
                    all_four=int(ok[pair,changed].all()),count_both=int(ok[pair,2].sum()),
                    steady_switched=int(turn[pair,flat].sum()),steady_both=int(ok[pair,flat].sum()),
                    positive=int((z>0).sum()),ties=int((z==0).sum()),mean=float(z.mean()),
                    diff_win=int(z.sum()>0),diff_gt025=int(z.sum()>.25),diff_lt025=int(z.sum()<-.25),diff_tie=int(z.sum()==0),both_positive=int((z>0).all())))
    return out

def paired_summary(items):
    assert items
    return dict(exchanges=len(items),**{k:(round(float(np.mean([r[k] for r in items])),7) if k=='mean'
                       else sum(r[k] for r in items)) for k in items[0] if k not in ('task','kind')})

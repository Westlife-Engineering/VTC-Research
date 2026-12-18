"""Read scores from original static answer records. Reconstruct visual signals independently of the scan."""
import sys
import argparse
import time
import numpy as np
from limit_inputs import (DIR,R,DS,s,g,load,run_dir,p4,hashfile,keyset,require,install,checked_csv,OUT,PH)
from statistics6 import _prepare,calibrate
from stages import load_scores

# Explicit contrast check for two fixed thresholds and the original threshold.
QUICK=(('MS0165','CT4060',3.),('MS0165','CT4060',4.),('MS0740','CT4197',2.))


def read(d,phase):
    q,x=load_scores(phase,d,load(p4.LOCK)['spec']['parent'])
    h,other=s.c.scores(phase,d,s.b.p5.check())
    require(q==h and np.array_equal(other[:,:len(s.ALL)],x[:,:len(s.ALL)]),'endpoint origins')
    folder=run_dir('shape-'+phase+'-'+d)
    protocol=load(folder/'accepted.json')
    m=load(folder/'maps.json')
    require(protocol['maps']==hashfile(folder/'maps.json') and protocol['order']==keyset(q)
         and hashfile(folder/'normalized.npy')==m['files']['normalized'],'risk raw input')
    base=np.load(folder/'normalized.npy',allow_pickle=False)
    fields={a:base[:,m['columns'].index(a)] for a in
        ('MS1339','MS0025','MS0924','MS1266','MS0740','MS0165')}
    fields['P4']=fields['MS1339']
    fields['mean4']=(fields['P4']+fields['MS0025']+fields['MS0924']+fields['MS1266'])/4.
    aliases=np.empty((len(q),2))
    refix=[g.risk.policy.ARMS.index(a) for a in g.risk.FORMULA]
    for cat in sorted(set(r['category'] for r in q)):
        take=np.flatnonzero([r['category']==cat for r in q])
        answers=np.ascontiguousarray(p4.responses(d,cat)[:,refix])
        proxy=answers.mean(axis=0)+answers.std(axis=0)*.5
        for col,side in enumerate((proxy.argmin(),proxy.argmax())):
            aliases[take,col]=x[take,int(g.risk.COLUMNS[side])]
    scores=np.column_stack((x,aliases,other[:,len(s.ALL):]))
    ids=g.ALIAS+s.b.p5.ARMS
    require(len(ids)==scores.shape[1] and set(s.REF)<=set(ids),'clean endpoints')
    return q,fields,{a:scores[:,i] for i,a in enumerate(ids)}


def pick(d,phase,spec,base=s.REF):
    q,z,arms=read(d,phase)
    cols=[]
    for sig,key,level in spec:
        pair=g.PROBES[key]
        cols.append(np.where(z[sig]>=level,arms[pair['high']],arms[pair['low']]))
    return q,np.column_stack([arms[k] for k in base]+cols)


def score(d,arms,caldata,testdata):
    c,a=caldata
    q,x=testdata
    cuts=calibrate(d,c,a,arm_ids=arms)
    ref=_prepare(d,'cal',c,a,arms,{})
    query=_prepare(d,'test',q,x,arms,{})
    require(not ref.groups&query.groups and not ref.ids&query.ids,'source leakage')
    values,detail=s.rs.evaluate(ref,query,cuts.cuts,0,len(arms),reps=0)
    return cuts,values[:,:, :].squeeze(axis=1),detail


def smoke(verify):
    import sklearn
    from sklearn.metrics import roc_auc_score,average_precision_score
    print('sklearn',sklearn.__version__,flush=True)
    above=[]
    prod=[]
    for d in DS:
        names=s.REF+tuple(f'{sig}_{k}_{int(t)}' for sig,k,t in QUICK)
        c,a=pick(d,'cal',QUICK)
        q,x=pick(d,'test',QUICK)
        cuts,v,u=score(d,names,(c,a),(q,x))
        cats=sorted(cuts.cuts)
        for i,cat in enumerate(cats):
            sel=[j for j,p in enumerate(q) if p['category']==cat]
            y=[q[j]['gold'] for j in sel]
            for j,name in enumerate(names):
                m,r=roc_auc_score(y,x[sel,j]),average_precision_score(y,x[sel,j])
                require(abs(m-u[i,5,j])<1.e-12 and abs(r-u[i,6,j])<1.e-12,'independent scorer')
                prod.append(dict(dataset=d,category=cat,arm=name,threshold=cuts.cuts[cat][name],
                          **dict(zip(s.rs.RAW,u[i,:,j],strict=True))))
        for j,name in enumerate(names):
            row=dict(dataset=d,arm=name,**dict(zip(s.rs.METRICS,v[:,j],strict=True)))
            if name not in s.REF:
                wins=(v[4,j]>v[4,:24]) if d=='KSDD2' else (
                    (v[0,j]>v[0,:24])&(v[1,j]<=v[1,:24])&(v[3,j]>=v[3,:24]-1.e-14))
                require(wins.all(),'failed witness '+name+' '+d)
                print(d,name,v[:,j].tolist(),int(wins.sum()),flush=True)
            above.append(row)
    target=OUT/'witness'
    if not verify:
        target.mkdir(parents=True,exist_ok=True)
    for k,t in [('sklearn',above),('sklearn_products',prod)]:
        checked_csv(target/(k+'.csv'),t,verify)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    install()
    smoke(args.verify)

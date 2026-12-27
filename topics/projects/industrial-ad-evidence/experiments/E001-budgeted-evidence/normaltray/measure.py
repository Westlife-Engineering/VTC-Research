"""Enumerate all fixed top-five masks. Retain separate count and localization metrics."""
from itertools import combinations
import numpy as np
from normaltray.rule import contrast
from targetpoint.local_measure import parse

def layouts(plan):
    all5=list(combinations(range(1,16),5))
    ix={x:i for i,x in enumerate(all5)}
    xx=np.arange(1,16)
    masks=np.array([np.isin(xx,subset) for subset in all5]+[np.zeros(15,bool),np.ones(15,bool)])
    assert masks.shape==(3005,15)
    n=len(all5)
    bins=dict(mean4=[n],full16=[n+1],uniform=np.arange(n))
    y,x=np.indices((3,5)).reshape(2,-1)
    ring=((x==0)|(x==4)).astype(int)+((y==0)|(y==2)).astype(int)
    counts=np.stack([masks[:n,ring==i].sum(axis=1) for i in range(3)],axis=1)
    for name,g in plan['layout'].items():
        j=ix[tuple(sorted(g))]
        bins[name]=[j]
        if name in ('both','empty','double'):
            bins['match_'+name]=np.flatnonzero((counts==counts[j]).all(1))
    return masks,bins

def unique_top(a,idx):
    # dimensions are allocation, tray, slot
    v=a[:,np.arange(len(idx)),idx]
    return (a>=v[:,:,None]).sum(2)==1

def macro(a,idx):
    return np.stack([a[:,idx==i].mean(axis=1) for i in np.unique(idx)],axis=1).mean(axis=1)

def assemble(rows,targets,masks):
    role=np.array([t['role'] for t in targets])
    label=np.array([t['goal'] for t in targets])
    gold=np.ones((len(targets),15),int)
    for j,t in enumerate(targets):
        for k in t['cells']:gold[j,k-1]=t['goal']
    assert np.all((gold==1).all(1)==(role=='normal'))
    def switch(fn):
        a,b=[np.stack([fn(r,key) for r in rows]) for key in ('mean4','full16')]
        return np.where(masks[:,None,:],b,a)
    actual=switch(lambda r,k:[parse(a) for a in r[k]['answers']])
    z0,z2=[switch(lambda r,k:contrast(r,k)[:,d]) for d in (0,1)]
    correct=actual==gold
    perfect=correct.all(2)
    norm=role=='normal'
    assert norm.sum()>0
    n=actual[:,norm,:]
    normal=dict(false_tray=(~perfect[:,norm]).sum(1),false_cell=(n!=1).sum((1,2)),
                false0=(n==0).sum((1,2)),false2=(n==2).sum((1,2)),
                other=((n<0)|(n>2)).sum((1,2)))
    results=[]
    for split in ('single','multi'):
        for d,z in ((0,z0),(2,z2)):
            b=(role==split)&(label==d)
            if not b.any():continue
            tray,ix=np.where((gold==d)&b[:,None])
            h=correct[:,tray,ix]
            s=z[:,tray,ix]
            ref=z[:,norm][:,:,ix]
            comp=(s[:,None,:]>ref)+.5*(s[:,None,:]==ref)
            u=comp.mean(axis=1)
            totals=dict(target_hit=h.sum(1),slot_hit=macro(h,ix),tray_perfect=perfect[:,b].sum(1),
                slot_auc=macro(u,ix),slot_gap=macro(s-ref.mean(1),ix),slot_logit=macro(s,ix),
                true_one_error=((~correct[:,b])&(gold[b]==1)).sum((1,2)))
            if split=='single':
                assert len(ix)==b.sum()
                top=unique_top(z[:,b],ix)
                both=top&(s>(z0 if d==2 else z2)[:,b].max(2))
                totals.update(locate=top.sum(1),slot_locate=macro(top,ix),
                              joint=both.sum(1),slot_joint=macro(both,ix))
            results.append((dict(split=split,goal=d,trays=int(b.sum()),targets=len(ix),slots=len(np.unique(ix))),totals))
    return normal,results

def yellow(targets):
    out=[]
    for d in (0,2):
        g=[t for t in targets if t['role']=='single' and t['goal']==d]
        a=np.array([t['yellow'] for t in g])*(d-1)
        ix=np.array([t['cells'][0]-1 for t in g])
        ok=unique_top(a[None],ix)
        out.append(dict(goal=d,trays=len(g),slots=len(np.unique(ix)),locate=int(ok.sum()),slot_locate=macro(ok,ix)[0]))
    return out

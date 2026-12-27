"""MA04. Audit native two-image answers, ordering and matched single-image questions."""
import csv
import numpy as np
from common import parent_file,save
from contrast.score import P
from F01.lock import load
from scorecard import parents,read,table,metric,dump_metrics

def main():
    par=parents()
    z=load(par[7],'pairs.npz')
    keys=read(par[7])['keys']
    with parent_file(par[6],'cases.csv').open() as f:
        cls={r['id']:r for r in csv.DictReader(f)}
    pred={}; vocab={}
    for i,p in enumerate(P):
        if p not in z['product']: continue
        for k,t in ((8,pred),(10,vocab)):
            batch=load(par[k+i%2],p+'.npz')
            for uid,choice,x in zip(batch['ids'],batch['choice'],batch['answer'],strict=True):
                if uid in cls: assert int(cls[uid]['b20'])==choice
                t[uid]=x.astype(float)
    # Scores are aligned to the first member. AB means pit then scratch.
    v=z['z']; raw=v[...,2]; valid=np.isin(raw,keys)
    m=(v[...,0]-v[...,1])*np.array([1,-1])[None,None,:,None]
    left=raw==np.asarray(keys)[None,None,:,None]
    right=raw==np.asarray(keys[::-1])[None,None,:,None]
    expected=np.stack([left[:,0,:,0],right[:,0,:,1]],axis=2)
    strict=m[:,0]*np.array([1,-1])>0
    agg=m.mean(2)
    selected=[]; prior=[]; yn=[]
    for group in z['ids']:
        assert [cls[k]['code'] for k in group[:2]]==['AK','HS'] and group[2] not in cls
        selected.append([int(cls[k][('first','second')[int(cls[k]['b20'])]]) for k in group[:2]])
        prior.append(np.stack([pred[k] for k in group]))
        yn.append(np.stack([vocab[k] for k in group]))
    h=np.array(selected)
    old=np.array(prior); yn=np.array(yn)
    binary=((old[...,0]-old[...,1])*np.array([1,-1,1,-1])).mean(-1)
    yesno=(yn[...,0]-yn[...,1])[...,[0,3]]
    detail=[]; summary=[]; single=[]
    for scope,index in [('all',np.ones(len(h),bool)),*[(p,z['product']==p) for p in P],
            *[('hit'+str(k),h.sum(1)==k) for k in range(3)]]:
        if not index.any(): continue
        def cnt(x): return int(x[index].sum())
        q=expected
        comp=agg[:,0]*[1,-1]>0
        summary.append(dict(scope=scope,n=cnt(np.ones(len(h))),n_hit_pit=cnt(h[:,0]),n_hit_scratch=cnt(h[:,1]),
                    valid_all=cnt(valid[:,0].all((1,2))),tie_any=cnt((m[:,0]==0).any((1,2))),
                    correct4=cnt(q.all((1,2))),strict4=cnt(strict.all((1,2))),
                    normal_order=cnt(q[:,0].all(1)),reverse_order=cnt(q[:,1].all(1)),
                    pit_both=cnt(q[:,:,0].all(1)),scratch_both=cnt(q[:,:,1].all(1)),
                    switch_both=cnt((left[:,0,:,0]!=left[:,0,:,1]).all(1)&valid[:,0].all((1,2))),
                    centered_pit=cnt(comp[:,0]),centered_scratch=cnt(comp[:,1]),centered_both=cnt(comp.all(1)),
                    preference=cnt(agg[:,0,0]>agg[:,0,1]),wrong_preference=cnt(agg[:,0,0]<agg[:,0,1]),
                    pit_control=cnt(left[:,1,:,0].all(1)),scratch_control=cnt(left[:,2,:,1].all(1)),
                    pit_control_both_questions=cnt(left[:,1].all((1,2))),
                    scratch_control_both_questions=cnt(left[:,2].all((1,2)))))
        for j,arm in enumerate(['full','hot']):
            for name in ['Q','D']:
                b=binary[:,:,j,0]; s=yesno[:,:,j,0]
                if name=='D':
                    b=b-binary[:,:,j,1];s=s-yesno[:,:,j,1]
                a=s[:,0]-s[:,1]
                single.append(dict(scope=scope,arm=arm,name=name,n=int(index.sum()),
                             binary_rank=cnt(b[:,0]>b[:,1]),binary_both=cnt((b[:,0]>0)&(b[:,1]<0)),
                             yn_pit=cnt(a[:,0]>0),yn_scratch=cnt(a[:,1]<0),
                             yn_both=cnt((a[:,0]>0)&(a[:,1]<0)),yn_rank=cnt(a[:,0]>a[:,1])))
    for i,p in enumerate(z['product']):
        detail.append(dict(product=p,pit=z['ids'][i,0],scratch=z['ids'][i,1],normal=z['ids'][i,2],
                         hit_pit=h[i,0],hit_scratch=h[i,1],pit_score=agg[i,0,0],scratch_score=agg[i,0,1],
                         correct=expected[i].sum(),switch=(left[i,0,:,0]!=left[i,0,:,1]).sum()))
    table('pairs.csv',summary)
    table('single.csv',single)
    table('audit.csv',detail)
    save('summary.json',dict(inputs=par,n=len(h),valid=int(valid.sum()),answers=valid.size))
    dump_metrics([metric('localwords','dev-paired','full',k,summary[0][k],'pairs','pairs.csv')
                  for k in ('correct4','strict4','centered_both','preference','pit_control','scratch_control')])

if __name__=='__main__':
    main()

"""MA03. Eight independent questions. No thresholds or type gates are learned."""
import csv
import numpy as np
from common import parent_file,save
from scorecard import parents,table,metric,dump_metrics
from contrast.score import P
from F01.lock import load
from F01.dual import auc
from localwords.score import LABELS

def gather():
    par=parents()
    with parent_file(par[8],'cases.csv').open() as f:
        labels={r['id']:r for r in csv.DictReader(f)}
    assert len(labels)==275
    samples=[]
    for i,p in enumerate(P):
        batch=load(par[6+i%2],p+'.npz')
        first=load(par[4+i%2],p+'.npz')
        np.testing.assert_array_equal(first['ids'],batch['ids'])
        for j,key in enumerate(batch['ids']):
            k=batch['choice'][j]
            label=labels.pop(key,None)
            code=-1 if label is None else LABELS.index(label['code'])
            if label is not None:
                assert int(label['b20'])==k and label['product']==p
            count=0 if label is None else int(label['first'])+int(label['second'])
            touched=False if label is None else bool(int(label[('first','second')[k]]))
            z=batch['answer'][j].astype(float)
            q,n=(z[...,0]-z[...,1]).transpose(1,0,2)
            prior=first['z'][j,k,[0,1,8,9]].astype(float).reshape(2,2,9)
            a,b=(prior[:,:,:8]-prior[:,:,8:]).transpose(1,0,2)
            samples.append(dict(product=p,y=code,hard=count==1,hit=touched,
                                Q=q,N=n,D=q-n,nineQ=a,nineD=a-b,legal=np.isin(z[...,2],[9454,2753])))
    assert not labels and len(samples)==506
    return samples

def main():
    records=gather()
    def f(k): return np.array([r[k] for r in records])
    p=f('product'); y=f('y'); hard=f('hard')
    ok=y==-1
    dual=np.isin(y,[0,3]); other=~dual&~ok
    stats=[]; panels=[]; metrics=[]; detailed=[]
    for name in ('Q','N','D','nineQ','nineD'):
        data=f(name)
        for u,arm in enumerate(('full','hot')):
            z=data[:,u]
            for scope,g in [('all',~ok),('dual',dual),('other',other),('hard',hard),('hard_other',hard&other),
                           ('hit_other',f('hit')&other),('hit_dual',f('hit')&dual),('hard_dual',hard&dual)]:
                a=z[g]; cls=y[g]; prod=p[g]
                lab=np.eye(8)[cls]
                expected=np.zeros_like(lab)
                groups=[]
                for product in P:
                    b=prod==product
                    if b.any():
                        expected[b]=lab[b].mean(0)
                        if len(np.unique(cls[b]))>1:
                            groups.append(((lab[b]-expected[b])*a[b]).sum(1).mean())
                gap=((lab-expected)*a).sum(1)
                stats.append(dict(scope=scope,name=name,arm=arm,n=g.sum(),gap=gap.mean(),macro=np.mean(groups),
                                  variable=len(groups),yes_true=((lab*a).sum(1)>0).sum(),top=(a.argmax(1)==cls).sum()))
                if scope in ('all','other','hard_other','dual'):
                    metrics.append(metric('localwords','dev-'+scope,name+'.'+arm,'yes_no_gap',gap.mean(),'logit','yn.csv'))
            for k,word in enumerate(LABELS):
                target=y==k; remainder=(y!=k)&~ok
                same=[]
                for product in P:
                    x=z[target&(p==product),k]; v=z[remainder&(p==product),k]
                    if len(x) and len(v):
                        same.append(auc(x,v))
                        detailed.append(dict(name=name,arm=arm,word=word,product=product,n=len(x),m=len(v),auc=same[-1]))
                panels.append(dict(name=name,arm=arm,word=word,n=target.sum(),yes=(z[target,k]>0).sum(),
                           others=remainder.sum(),yes_other=(z[remainder,k]>0).sum(),normal=ok.sum(),
                           yes_normal=(z[ok,k]>0).sum(),ties=(z[:,k]==0).sum(),eligible=len(same),
                           macro=np.mean(same) if same else ''))
    table('yn.csv',stats);table('classes.csv',panels);table('details.csv',detailed)
    save('summary.json',dict(inputs=parents(),n=506,positive=int((~ok).sum()),normal=int(ok.sum()),
         legal=f('legal').sum(0).tolist()))
    dump_metrics(metrics)

if __name__=='__main__':
    main()

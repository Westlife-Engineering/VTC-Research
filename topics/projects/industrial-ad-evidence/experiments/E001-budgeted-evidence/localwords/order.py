"""MA03 post-hoc. Resolve A/B ties by the model's actual full-vocabulary argmax."""
import numpy as np
from F01.lock import load
from F01.dual import auc
from contrast.score import P
from localwords.pairscore import collect
from scorecard import parents,table,read,save,metric,dump_metrics

def main():
    par=parents()
    rows,_=collect()
    products=read(par[9])['eligible']
    assert len(products)==3
    predictions={}
    for i,p in enumerate(P):
        t=load(par[6+i%2],p+'.npz')
        predictions.update(zip(t['ids'],t['answer'][:,:,:, :,2]))
    arms=('full','hot','spread','other')
    out=[]; raw=[]; reports=[]
    for m,arm in enumerate(arms):
        for name in ('Q','N','D'):
            items=[r for r in rows if r['name']==name and r['arm']==arm and r['product'] in products]
            d=np.stack([r['v'] for r in items])
            y=np.array([r['y'] for r in items],bool)
            p=np.array([r['product'] for r in items])
            assert len(y)==74 and y.sum()==44
            # Decoded d, dimensions (word order x letter assignment); its four orthogonal contrasts.
            basis=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
            x=d@basis.T/4
            np.testing.assert_array_equal(x@basis,d)
            v={f'q{i}':d[:,i] for i in range(4)}
            v.update(stable=x[:,0],letter=x[:,1],first_word=x[:,2],ordinal=x[:,3],
                     ab=d[:,[0,3]].mean(1),ba=d[:,[1,2]].mean(1))
            if name in ('Q','N'):
                r=np.stack([predictions[t['id']][m,int(name=='N')] for t in items])
                assert np.isin(r,[32,33]).all()
                # The smaller token is A. In the exact tie case torch.argmax returns A.
                np.testing.assert_array_equal(r,32+(d*basis[1]<0))
                pit=r==np.array([32,33,32,33])
                good=pit==y[:,None]
                strict=d*(2*y.astype(int)-1)[:,None]>0
                ordinal=good.copy()
                ordinal[:,[1,2]]=~ordinal[:,[1,2]]
                for g in ('all',*products):
                    take=np.ones(len(y),bool) if g=='all' else p==g
                    z=good[take]
                    raw.append(dict(arm=arm,name=name,group=g,n=take.sum(),
                                  ties=(d[take]==0).any(1).sum(),all4=z.all(1).sum(),strict4=strict[take].all(1).sum(),
                                  ab=z[:,[0,3]].all(1).sum(),ba=z[:,[1,2]].all(1).sum(),
                                  as_ordinal=ordinal[take].all(1).sum(),
                                  **{'q'+str(i):u for i,u in enumerate(z.sum(0))}))
            for k,z in v.items():
                a=[auc(z[y&(p==q)],z[(~y)&(p==q)]) for q in products]
                out.append(dict(arm=arm,name=name,component=k,n=len(y),macro=np.mean(a),win=sum(u>.5 for u in a),
                           pit=z[y].mean(),scratch=z[~y].mean(),gap=np.mean([z[y&(p==q)].mean()-z[(~y)&(p==q)].mean() for q in products]),
                           **dict(zip(products,a))))
                if name=='Q':
                    reports.append(metric('localwords','dev-pit-scratch',arm+'.'+k,'macro',np.mean(a),'auc','direction.csv'))
    table('direction.csv',out)
    table('argmax.csv',raw)
    dump_metrics(reports)
    save('summary.json',dict(inputs=par,n=74,products=products))

if __name__=='__main__':
    main()

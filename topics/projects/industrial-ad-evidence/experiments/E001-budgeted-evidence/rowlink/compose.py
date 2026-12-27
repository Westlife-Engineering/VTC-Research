"""MB05 matched-cost decomposition by question symmetries. No tiling of backgrounds."""
import numpy as np
from common import save
from rowlink.score import load,UV,INTER,n
from scorecard import table,parents


def combinations(x):
    yield 'one',x
    yield 'colors',x.mean(axis=-2,keepdims=True)
    yield 'orders',x.mean(axis=-1,keepdims=True)
    yield 'both',x.mean(axis=(-1,-2),keepdims=True)


def count(local,relation):
    t,b,eq,d=local[:,:,0],local[:,:,1],local[:,:,0]*local[:,:,1],relation
    ls=(t>0)&(b>0)
    r=d>0
    return dict(n=eq.size,top=n(t>0),bottom=n(b>0),located=n(ls),calc=n(eq>0),
         direct=n(r),calc_tie=n(eq==0),direct_tie=n(d==0),
         loc_not_dir=n(ls&~r),dir_not_loc=n(r&~ls),
         loc4=n(ls.all(axis=1)),calc4=n((eq>0).all(axis=1)),direct4=n(r.all(axis=1)),
         sets=eq.size//4,loc_all=n(ls.all(axis=(1,2,3))),dir_all=n(r.all(axis=(1,2,3))))


def main():
    run=parents()[0]
    s,rec,data=load(run)
    prefix=s['model']+'B-'+s['stage']
    tab,pr=[],[]
    target=np.array([[1.,-1.],[1.,-1.],[1.,1.],[1.,1.]])
    z={}
    for arm in s['rows']:
        p=np.array([r['arms'][arm]['pair'] for r in rec])
        z[arm]=(p[:,:,0]-p[:,:,1]).reshape(-1,4,4,2,2)*target[None,None,:,:,None]
    if 'top' in z:
        # Specialized reads use a different set of 49 rows per question.
        z['split']=np.stack([z['top'][:,:,0],z['bottom'][:,:,1],
                            z['top'][:,:,2],z['bottom'][:,:,3]],axis=2)
    for arm,g in z.items():
        for label,a in combinations(g):
            queries=8//(a.shape[-1]*a.shape[-2])
            # Read scores without any label. Gold signs only enter the subsequent tally.
            local=a[:,:,:2]
            direct=(a[:,:,2]-a[:,:,3])/2
            m=local*UV[None,:,:,None,None]
            d=direct*INTER[None,:,None,None]
            r=count(m,d)
            if arm=='split':
                r={k:v for k,v in r.items() if 'dir' not in k}
            tab.append(dict(arm=arm,combine=label,questions=queries,**r))
            for product in sorted(set(row['product'] for row in data)):
                ix=[row['product']==product for row in data]
                r=count(m[ix],d[ix])
                if arm=='split':
                    r={k:v for k,v in r.items() if 'dir' not in k}
                pr.append(dict(arm=arm,combine=label,product=product,**r))
    table(prefix+'-decomp.csv',tab)
    table(prefix+'-decomp-products.csv',pr)
    save('summary.json',dict(run=run,units=len(data),rows=len(tab),full=[d for d in tab if d["arm"]=="full"]))


if __name__=='__main__':
    main()

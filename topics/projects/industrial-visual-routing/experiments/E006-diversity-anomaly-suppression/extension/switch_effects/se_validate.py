"""Recompute W and the controls on the five fixed points, then explain high-side AP by AP192 rank."""
from argparse import ArgumentParser
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score

import se_read as sr
from se_read import DS,K,install,require,checked_csv,OUT,TOL,sm,SIGNALS


def scores(c,y):
    z=y>0
    return (roc_auc_score(z,c),average_precision_score(z,c))


def independently(q,z,t,columns,r,reverse):
    i,j=[columns.index(r[k]) for k in ('low','high')]
    if reverse:
        i,j=j,i
    n=q['normal']
    mu=n[:,j].mean()-n[:,i].mean()
    quant=np.percentile(n[:,j],95)-np.percentile(n[:,i],95)
    # The registered P21 center reduces over the original full row-major matrix.
    # Assert the difference before applying that exact floating point value.
    delta=q['center'][:,j]-q['center'][:,i]
    require(np.allclose([mu,quant],delta,rtol=0,atol=TOL),'center mismatch')
    high=q[z+'_risk'][SIGNALS.index(r['signal'])]>=t
    lo,up,base=q[z+'_scores'][[i,j,columns.index('AP192')]]
    w=lo.copy()
    w[high]=up[high]
    def shift(x,v):
        out=x.copy()
        out[high]+=v
        return out
    m,v=delta
    left,right=(lo,w) if z=='cal'else (w,lo)
    return np.stack([lo,up,w,base,shift(lo,m),shift(w,-m),shift(base,m),
                     shift(lo,v),shift(w,-v),shift(base,v),left,right]),high


def per_positive(x,y):
    pos=x[y>0]
    neg=x[y==0]
    greater=pos[:,None]>neg
    above=(pos[:,None]<=pos).sum(1)
    ap=above/(above+(~greater).sum(1))
    auc=greater.mean(1)+.5*(pos[:,None]==neg).mean(1)
    require(np.allclose([auc.mean(),ap.mean()],scores(x,y),rtol=0,atol=TOL),'AP per positive')
    return np.stack([auc,ap],-1)


def ap_blocks(r,endpoint,h,y,v):
    idx=np.flatnonzero(h)
    x=endpoint[:,idx]
    z=y[idx]
    terms=[per_positive(x[j],z)for j in (0,1)]
    movement=terms[1]-terms[0]
    raw=x[3,z>0]
    a=np.sort(raw)
    p=(np.searchsorted(a,raw)+np.searchsorted(a,raw,side='right'))/(2*len(a))
    band=(p*4).astype(int)
    require(np.isin(band,[0,1,2,3]).all(),'bands')
    for k in range(4):
        take=band==k
        row=dict(case=r['case'],arm=r['arm'],precision=sm.PRECISION[v],quartile=k+1,
               n=int(take.sum()),positive=len(a),negative=int((z==0).sum()))
        for i,key in enumerate(('auroc','ap')):
            u=movement[take,i]
            row[key]=float(u.sum()/len(a))
            row[key+'_plus']=int((u>TOL).sum())
            row[key+'_minus']=int((u<-TOL).sum())
        yield row


def main(verify):
    install()
    root,rec,rows,links=sr.signed_input()
    points=sr.groups(rows,links)['point']
    audits=[]
    blocks=[]
    for j,h in enumerate(rec['pieces']):
        path,meta=sr.product(root,j,h)
        with np.load(path/'input.npz')as z:
            x={k:z[k]for k in z.files}
        with np.load(path/'effects.npz')as d:
            obs=d['observed']
            cuts=d['cut']
            ranks=d['within']
        labels=x['labels']
        expected=np.array([labels==1,labels==0,labels>0])
        for i in points:
            r=rows[i]
            for a in range(2):
                m,t=independently(x,'cal',r['t'],meta['columns'],r,a)
                n,b=independently(x,'test',r['t'],meta['columns'],r,a)
                for v,op in enumerate((lambda z:z,lambda z:np.round(z*8.)/8.)):
                    work,query=op(m),op(n)
                    cut=np.sort(work)[:,int(np.ceil(.95*work.shape[1]))-1]
                    alarm=query>cut[:,None]
                    check=alarm.astype(int)@expected.astype(int).T
                    require(np.array_equal(cut,cuts[i,a,v]) and
                            np.array_equal(check,obs[i,a,v,:,:3]),'fixed point alarms')
                    gap=abs(np.asarray([scores(y,labels)for y in query])-obs[i,a,v,:,3:5])
                    pair=[]
                    for side,take in enumerate((~b,b)):
                        if set(labels[take]>0)=={False,True}:
                            calc=np.asarray([scores(y[take],labels[take])for y in query[:4]])
                            pair.extend(np.abs(calc-ranks[i,a,v,side]).ravel())
                        else:
                            require(np.isnan(ranks[i,a,v,side]).all(),'nonexistent grouping')
                    err=max([float(gap.max()),*pair])
                    require(err<TOL,'unmatched sklearn result')
                    audits.append(dict(dataset=meta['dataset'],product=meta['product'],case=r['case'],
                            direction=sr.DIRECTIONS[a],mode=sm.PRECISION[v],full=12,within=len(pair)//2,max_abs=err))
                    if meta['dataset']==K and a==0:
                        blocks.extend(ap_blocks(r,query,b,labels,v))
    print(checked_csv(OUT/'audit.csv',audits,verify))
    print(checked_csv(OUT/'KSDD2/high_rank.csv',blocks,verify))
    print(sum(v['full']+v['within']for v in audits),max(v['max_abs']for v in audits),verify)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)

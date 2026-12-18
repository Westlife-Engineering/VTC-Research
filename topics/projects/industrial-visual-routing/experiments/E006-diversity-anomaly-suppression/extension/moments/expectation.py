"""Analytic effects for independent categorical choices. No averaged logits or rerouting."""
import numpy as np

from common6 import ALL, require
from mechanism6 import fraction_tables, order_tables
import projected as p
from utilities import read
from cache_maps import ORDERS, open_column

L=len(p.PAIRS)
H=len(p.GROUP)*len(p.OPS)
G=np.array([p.GROUP.index(g) for g,_,_ in p.PAIRS])
U=np.array([p.OPS.index(u) for _,u,_ in p.PAIRS])
ARM_NAMES=tuple(p.arm(g,u,h,b) for g,u,b in p.PAIRS for h in (True,False))
COL=np.asarray([ORDERS.index(a) for a in p.FORMULA])
REF=p.ANCHOR


def weighted_auc(label,score,probs):
    """Sum all cross-image win probabilities by exact tie blocks in sorted score order."""
    n,h=score.shape
    require(label.shape==(n,) and label.dtype==bool and 0<label.sum()<n
            and probs.shape[0]==n and probs.shape[2]==h and np.isfinite(score).all()
            and (probs>=0).all() and np.max(abs(probs.sum(-1)-1))<1.e-10,'weighted ROC inputs')
    pos=np.repeat(label,h)
    flat=score.ravel()
    ix=np.argsort(flat,kind='stable')
    starts=np.r_[0,np.flatnonzero(np.diff(flat[ix])!=0)+1]
    estimates=[]
    for begin in range(0,probs.shape[1],48):
        mass=probs[:,begin:begin+48].transpose(0,2,1).reshape(n*h,-1)[ix]
        plus=np.add.reduceat(mass*pos[ix,None],starts,axis=0)
        minus=np.add.reduceat(mass*(~pos[ix,None]),starts,axis=0)
        estimates.append((plus*(minus.cumsum(0)-.5*minus)).sum(0))
    return np.concatenate(estimates)/(label.sum()*(n-label.sum()))


def probability(raw,high):
    n=len(high)
    base=raw.reshape(n,H,2,p.N)
    extra=raw[:,G[H:],U[H:]]
    flip=np.where(high[:,None,None,None],extra,extra[:,:,::-1])
    return np.concatenate((base,flip),axis=1)


def balance(chances,H0,y,u):
    gap=chances[:,:,0]-chances[:,:,1]
    stats=gap@H0
    cdf=(y[:,:,None]<=np.unique(y)[None,None]).mean(0)
    ks=np.zeros(gap.shape[:2])
    for start in range(0,len(gap),24):
        ks[start:start+24]=np.max(abs(gap[start:start+24]@cdf),axis=-1)
    norm=np.maximum(1.,np.linalg.norm(u,axis=-1))
    active=np.abs(gap).sum(-1)>0
    gain=(gap*u).sum(-1)
    residual=abs(stats)
    require((residual[:,:,0]<1.e-10).all() and (residual[:,G>=1,1]<=p.TOL).all()
            and (residual[:,G>=2,2:4]<=p.TOL).all() and (residual[:,G>=3,4:]<=p.TOL).all()
            and (ks>=-1.e-10).all() and ks.max()<=1.+1.e-10 and
            np.all(gain[:,:H]>=-1.e-9*norm[:,:H]),'conditional balance failed')
    return dict(active=active,utility_gain=gain,mean_error=residual[:,:,1],
                second_error=residual[:,:,2],variance_error=residual[:,:,3],
                cdf_error=residual[:,:,4:].max(-1),full_cdf_error=ks)


def analytic(ds,q,x,meta):
    n=len(q)
    utility=read('test',ds)
    order=open_column(ds,'test','order')[:,COL].astype(np.int64)
    selected=np.sort(order,axis=-1)
    equal=(selected[:,p.KEEP]==selected[:,[REF]]).all(2)
    positive=np.array([bool(s['gold']) for s in q])
    micro=np.array([bool(s.get('micro')) for s in q])
    cats=np.array([s['category'] for s in q])
    chosen=meta['choices'][:,1:]
    loc=np.full(len(ALL),-1)
    loc[p.COLS]=np.arange(p.N)
    require((loc[chosen]>=0).all() and (positive[micro]).all() and
            np.array_equal(x[:,len(ALL)+1:len(ALL)+len(p.PATHS)],np.take_along_axis(x,chosen,axis=1)),
            'incorrect actual response')
    realized=np.take_along_axis(equal,loc[chosen],axis=1)
    area=np.zeros((n,p.N))
    entire=np.zeros_like(area)
    hit=np.zeros_like(area)
    for i in np.flatnonzero(micro):
        ranks=order_tables(order[i],REF)[0]
        values,partial,full=fraction_tables(ranks,*q[i]['target'])
        area[i]=values[p.KEEP,-1]
        entire[i]=full[p.KEEP,-1]
        hit[i]=partial[p.KEEP,-1]
    sums={k:np.zeros(L*2) for k in ('same','same_micro','area','entire','hit','utility')}
    audit={}
    auc=[]
    for cat in sorted(set(cats)):
        ids=np.flatnonzero(cats==cat)
        ref=p.normal_response(ds,cat)[:,p.KEEP]
        wt=probability(meta['probability'][ids],meta['risk'][ids]>=2.)
        require(np.max(abs(wt.sum(-1)-1.))<1.e-12,'incomplete assignment')
        u=utility[ids][:,U][:,:,p.KEEP]
        for key,value in balance(wt,p.nuisance(ref),ref,u).items():
            if key not in audit:
                audit[key]=np.empty((n,L))
            audit[key][ids]=value
        probs=wt.reshape(len(ids),L*2,p.N)
        sampling=chosen[ids].reshape(len(ids),L*2,len(p.SEEDS))
        check=p.sample(wt,meta['coin'][ids]).reshape(sampling.shape)
        require(np.array_equal(check,sampling),'sampled endpoint drift')
        auc.append(weighted_auc(positive[ids],x[ids][:,p.COLS],probs))
        for k,field in [('same',equal),('same_micro',equal&micro[:,None]),('area',area),
                        ('entire',entire),('hit',hit)]:
            sums[k]+=np.einsum('ijk,ik->j',probs,field[ids])
        sums['utility']+=np.einsum('ijkl,ijl->jk',wt,u).reshape(-1)
    expected=[]
    for j,a in enumerate(ARM_NAMES):
        g=p.DESIGN[a]
        expected.append(dict(dataset=ds,arm=a,group=g['group'],utility=g['utility'],direction=g['direction'],
                             n=n,micro=int(micro.sum()),auroc=np.mean(auc,axis=0)[j],
                             area=sums['area'][j]/micro.sum(),full=sums['entire'][j]/micro.sum(),
                             hit=sums['hit'][j]/micro.sum(),proxy=sums['utility'][j]/n,
                             same=sums['same'][j]/n,same_micro=sums['same_micro'][j]/micro.sum()))
    checks=[]
    for j,(group,u,switch) in enumerate(p.PAIRS):
        row=dict(dataset=ds,arm=ARM_NAMES[2*j],group=group,utility=u,risk=int(switch))
        for k,data in audit.items():
            row[k+'_mean']=data[:,j].mean()
            row[k+'_max']=data[:,j].max()
            row[k+'_micro']=data[micro,j].mean()
        require(abs(row['utility_gain_mean']-(expected[2*j]['proxy']-expected[2*j+1]['proxy']))<1.e-10,
                'utility delta')
        checks.append(row)
    same=[dict(dataset=ds,arm=a,n=n,micro=int(micro.sum()),same=int(realized[:,i].sum()),
               same_micro=int(realized[micro,i].sum())) for i,a in enumerate(p.PATHS[1:])]
    return dict(expectation=expected,checks=checks,same_input=same)

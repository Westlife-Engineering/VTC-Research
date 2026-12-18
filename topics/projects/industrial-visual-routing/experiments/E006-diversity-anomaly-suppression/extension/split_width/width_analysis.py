"""P20 score attribution, assignment counts and comparison with equal-budget controls."""
from itertools import product

import numpy as np
from common6 import ALL,require,run_dir
import split as p
from statistics6 import read_calibration

CONTROLS=('V','AN16','AP192','SETS_VLM','ADORE_SINGLE','ADORE_RANK',
          'MMR_A_FIRST','MMR_A_NORM','KEEP_GRID','DINO192','PC_MAP_1','PC_MAP_5')
EPS=(-1.e-6,0.,1.e-6)


def ap_parts(y,score,high,enforce=False):
    """Attribute each positive to precision at its whole tie block, then divide by all positives."""
    require(score.ndim==2 and len(y)==len(score)==len(high) and 0<y.sum()<len(y)
            and np.isfinite(score).all(),'AP inputs')
    if enforce:
        order=np.lexsort((-score,np.broadcast_to((~high)[:,None],score.shape)),axis=0)
    else:
        order=np.argsort(-score,axis=0,kind='stable')
    j=np.arange(score.shape[1])
    s=score[order,j]
    h=high[order]
    end=s[:-1]!=s[1:]
    if enforce:
        end|=h[:-1]!=h[1:]
    close=np.vstack((end,np.ones((1,len(j)),bool)))
    last=np.minimum.accumulate(np.where(close,np.arange(len(y))[:,None],len(y))[::-1],axis=0)[::-1]
    yy=y[order]
    credit=(yy.cumsum(0)[last,j]/(last+1))*yy/y.sum()
    return (credit*~h).sum(0),(credit*h).sum(0)


def occupancy(dataset,category,ctx,values,y,micro,high,choices):
    n=len(p.W)
    shaped=choices.reshape(len(choices),n,n)
    for side,use in [('low',~high),('high',high)]:
        slab=shaped[use]
        first=slab[:,0,:] if side=='high' else slab[:,:,0]
        reference=first[:,p.W.index(p.SETTINGS[ctx][-1])]
        require(np.array_equal(np.broadcast_to(first[:,None,:] if side=='high' else first[:,:,None],
                                                slab.shape),slab),'side leakage')
        for l,w in enumerate(p.W):
            chosen=first[:,l]
            counts={a:int((chosen==i).sum()) for a,i in zip(p.FORMULA,p.HOST,strict=True)}
            require(sum(counts.values())==int(use.sum()),'formula accounting')
            yield dict(dataset=dataset,category=category,context=ctx,side=side,width=w,images=len(chosen),
                 positive=int((y&use).sum()),micro=int((micro&use).sum()),
                 different_origin=int(np.sum(chosen!=reference)),
                 different_hard=int(np.sum(chosen!=first[:,0])),
                 different_flat=int(np.sum(chosen!=first[:,-1])),
                 different_prev=int(np.sum(chosen!=first[:,max(0,l-1)])),
                 responses=len(np.unique(values[use,l if side=='high' else l*n])),
                 occupied=int(np.count_nonzero(list(counts.values()))),**counts)


def response(ds,q,x,meta,est,z):
    choices=meta['choices']
    score=x[:,len(ALL):len(ALL)+len(p.PATHS)]
    y=np.array([bool(r['gold']) for r in q])
    micro=np.array([bool(r.get('micro')) for r in q])
    cats=sorted({r['category'] for r in q})
    bands=[]
    transfers=[]
    mix=[]
    totals=np.zeros((6,len(p.PATHS)))
    for category in cats:
        idx=np.flatnonzero([r['category']==category for r in q])
        local=score[idx]
        pos=y[idx]
        mi=micro[idx]
        for ctx,(s,t,c,ref) in enumerate(p.SETTINGS):
            zz=z[s][idx]
            high=zz>=t
            sl=slice(ctx*p.SIZE,(ctx+1)*p.SIZE)
            v=local[:,sl]
            pick=choices[idx,sl]
            mix.extend(occupancy(ds,category,ctx,v,pos,mi,high,pick))
            direct=ap_parts(pos,zz[:,None],high)
            before=ap_parts(pos,v,high,True)
            actual=ap_parts(pos,v,high)
            for k,part in enumerate((*direct,*before,*actual)):
                totals[k,sl]+=part
            bands.append(dict(dataset=ds,category=category,context=ctx,signal=s,t=t,c=c,
                  low_pos=int((pos&~high).sum()),low_neg=int((~pos&~high).sum()),
                  high_pos=int((pos&high).sum()),high_neg=int((~pos&high).sum()),
                  at_threshold=int(np.sum(zz==t)),direct_ap=float(sum(direct)[0])))
            for a in (p.ORIGINS[ctx],p.SEEN[ctx,16.,4.],p.SEEN[ctx,4.,16.],
                      p.SEEN[ctx,1.,4.],p.SEEN[ctx,4.,1.],p.SEEN[ctx,'flat','flat']):
                j=p.PATHS.index(a)-ctx*p.SIZE
                transfers.append(dict(dataset=ds,category=category,context=ctx,arm=a,
                     direct_low=direct[0][0],direct_high=direct[1][0],
                     grouped_low=before[0][j],grouped_high=before[1][j],
                     actual_low=actual[0][j],actual_high=actual[1][j]))
    totals/=len(cats)
    np.testing.assert_allclose(totals[4]+totals[5],est['ap'][0,len(ALL):len(ALL)+len(p.PATHS)],
                               rtol=0,atol=1.e-12)
    rows=[]
    for j,arm in enumerate(p.PATHS):
        u,v,w,e,h,m=totals[:,j]
        rows.append(dict(dataset=ds,arm=arm,direct_ap=u+v,grouped_ap=w+e,actual_ap=h+m,
                   within_low=w-u,within_high=e-v,cross_low=h-w,cross_high=m-e))
    return dict(occupancy=mix,contributions=transfers,bands=bands,attribution=rows)


def control_limits(ds,q,x,est,cal_tag):
    cuts=read_calibration(run_dir(cal_tag)/'cuts.json')
    require(cuts.arm_ids==p.ARMS,'input order')
    ref=np.array([p.ARMS.index(a) for a in CONTROLS])
    ids=np.r_[ref,np.arange(len(ALL),len(ALL)+len(p.PATHS))]
    cat=[row['category'] for row in q]
    names=sorted(set(cat))
    idx=np.searchsorted(names,cat)
    values=x[:,ids]
    threshold=np.asarray([[cuts.cuts[c][p.ARMS[i]] for i in ids] for c in names])[idx]
    micro=np.asarray([bool(row.get('micro')) for row in q])
    normal=np.asarray([not row['gold'] for row in q])
    m=[]
    f=[]
    for eps in EPS:
        hit=values>(threshold+eps)
        m.append(hit[micro].sum(0))
        f.append(hit[normal].sum(0))
    m,f=np.asarray(m),np.asarray(f)
    require(np.array_equal(m[1],est['micro_tp'][0,ids]) and np.array_equal(f[1],est['fp'][0,ids]),
            'alarms vs signed draws')
    auc,ap=est['auroc'][0,ids],est['ap'][0,ids]
    n=len(CONTROLS)
    ready=auc[n:]>=auc[:n].max()-1.e-14
    w=[]
    for a,b in product(range(3),repeat=2):
        w.append((m[a,n:]>m[b,:n].max())&(f[a,n:]<=f[b,:n].min())&ready)
    robust=np.stack(w)
    result=[]
    for j,a in enumerate(p.PATHS,n):
        margin=ap[j]-ap[:n].max()
        strict=bool(robust[4,j-n])
        result.append(dict(dataset=ds,arm=a,screen=int(margin>0 if ds=='KSDD2' else strict),
                      strict=int(strict),eps_all_count=int(robust[:,j-n].sum()),
                      micro_margin=int(m[1,j]-m[1,:n].max()),false_margin=int(f[1,:n].min()-f[1,j]),
                      auroc_margin=auc[j]-auc[:n].max(),ap_margin=margin))
    return result


def radii(ds,est):
    c=[p.ARMS.index(a) for a in CONTROLS]
    for k,matrix in est.items():
        x=matrix[:,len(ALL):len(ALL)+len(p.PATHS)]
        e=x[1:]-x[0]
        y=matrix[:,c]
        r=y[1:]-y[0]
        valid=np.isfinite(e).all(1)&np.isfinite(r).all(1)
        require(valid.any() and np.isfinite(x[0]).all() and np.isfinite(y[0]).all(),'invalid draws')
        e,r=e[valid],r[valid]
        joint=np.maximum(e.max(1)-r.min(1),r.max(1)-e.min(1))
        yield dict(dataset=ds,metric=k,family='all_controls',comparisons=e.shape[1]*len(c),
                   radius=np.quantile(joint,.95),reps=len(joint))
        for ctx in range(len(p.SETTINGS)):
            u=e[:,ctx*p.SIZE:(ctx+1)*p.SIZE]
            yield dict(dataset=ds,metric=k,family='context_'+str(ctx),
                       comparisons=p.SIZE*(p.SIZE-1)//2,radius=np.quantile(np.ptp(u,axis=1),.95),
                       reps=len(joint))

"""P24 single-product estimands. Differences never enter the observed scores."""
import numpy as np
import se_permutation as pm

METHODS=('L','U','W','AP192','Bm','Rm','Am','Bq','Rq','Aq','calL_testW','calW_testL')
SHIFT=('mean','q95')
PRECISION=('original','rounded')
SWAPS=('both','cal','test')
TYPES=('normal','micro','other')
METRICS=('micro_tp','fp','tp','auroc','ap','micro_at_05')
REFERENCE=('L','AP192')
ALERT=('neither','plus','minus','both')
RANK=('loss','tie','win')


def require(condition,why):
    if not condition:
        raise ValueError(why)


def merge(x):
    return np.rint(x*8.)/8.


def cut(a):
    k=(95*a.shape[-1]+99)//100-1
    return np.partition(a,k,axis=-1)[...,k]


def matrix(low,high,ap,mask,shift):
    switched=np.where(mask,high,low)
    vals=[low,high,switched,ap]
    for u in shift:
        move=np.where(mask,u,0.)
        vals.extend([low+move,switched-move,ap+move])
        require(np.allclose((low+move)+(switched-move),low+switched,atol=1.e-13,rtol=0),'position sum')
    return np.stack(vals)


def columns(values,gate,shift,calibration):
    x=matrix(*values,gate,shift)
    ids=[0,2] if calibration else [2,0]
    return np.concatenate([x,x[ids]])


def detail(cal,x,labels,ca,ta,shift,metrics,rank=True):
    """One orientation. Input matrices have rows L, U, AP192, then aligned images."""
    a=columns(cal,ca,shift,True)
    b=columns(x,ta,shift,False)
    cuts=cut(a)
    require(np.array_equal(merge(cuts),cut(merge(a))),'nonmonotone transfer')
    counts=[]
    for side in (False,True):
        m=ta==side
        counts.append([int((ca==side).sum()),*np.bincount(labels[m],minlength=3).tolist()])
    out={'counts':np.asarray(counts,np.int32),'shift':np.asarray(shift,dtype=float)}
    vals=[]
    pos,neg=labels>0,labels==0
    for score,c in ((b,cuts),(merge(b),merge(cuts))):
        alarms=score>c[:,None]
        changes=alarm_counts(alarms,ta,labels)
        values=metrics(score,c,labels)
        require(np.array_equal(values[10,3:],values[2,3:]) and
                np.array_equal(values[11,3:],values[0,3:]),'cutoff effect on ranking')
        row={'observed':values,'cut':c,'alarms':changes}
        if rank:
            pair,within=rankings(score[:4],pos,neg,ta)
            by=pair.sum((0,1))
            weights=np.arange(3)*.5
            expected=np.array((by.sum(1)@weights,by.sum(0)@weights))/by.sum()
            require(np.allclose(values[[0,2],3],expected,rtol=0,atol=1.e-14),'AUROC closure')
            row.update(pair=pair,within=within)
        vals.append(row)
    out.update({k:np.stack([r[k]for r in vals])for k in vals[0]})
    return out


def alarm_counts(alarms,gate,labels):
    """[method, comparator, H, truth, state] with 1=alarm gained and 2=alarm lost."""
    n=len(alarms)
    code=(gate*3+labels)*4
    offset=np.arange(n)[:,None]*24
    def table(i):
        k=code+alarms+2*alarms[i]+offset
        return np.bincount(k.ravel(),minlength=n*24).reshape(n,2,3,4)
    return np.stack((table(0),table(3)),axis=1).astype(np.uint16)


def rankings(scores,pos,neg,ta):
    """Same positive/negative pairs in both endpoints. A missing class leaves an explicit NaN."""
    f=ta[pos,None]*2+ta[None,neg]
    def index(a):
        return np.sign(a[pos,None]-a[None,neg]).astype(np.int8)+1
    code=f*9+index(scores[0])*3+index(scores[2])
    pairs=np.bincount(code.ravel(),minlength=36).reshape(2,2,3,3).astype(np.int32)
    within=np.full((2,4,2),np.nan)
    for side in (False,True):
        take=ta==side
        if not pos[take].any() or not neg[take].any():
            continue
        within[int(side)]=pm._rank_metrics(scores[:,take],pos[take],neg[take],pos[take])[:,:2]
        require(np.array_equal(within[int(side),int(side)],within[int(side),2]),'branch identity')
    return pairs,within


def shuffled(cal,x,labels,ca,ta,perm):
    return np.stack([pm.evaluate(a[0],a[1],b[0],b[1],ca,ta,labels,*perm)
                  for a,b in ((cal,x),(merge(cal),merge(x)))])


def pool(x,n,denominator):
    """Sum product arrays, then macro-average AUROC/AP and use the micro denominator at 5% FPR."""
    out=x.copy()
    out[...,3:5]/=n
    out[...,5]/=denominator
    return out


def calibration_effect(x):
    """Evaluation order is L, change-cal, change-test, W."""
    l,only_c,only_t,w=x[...,0,:],x[...,11,:],x[...,10,:],x[...,2,:]
    return factorial(l,only_c,only_t,w)


def factorial(l,b,r,w):
    """Mean over two orders, followed by the interaction (not an extra contribution)."""
    cross=w-b-r+l
    i=b-l+.5*cross
    j=r-l+.5*cross
    require(np.allclose(i+j,w-l,atol=1.e-12,rtol=0),'contrast closure')
    return np.stack([i,j,cross],axis=-2)

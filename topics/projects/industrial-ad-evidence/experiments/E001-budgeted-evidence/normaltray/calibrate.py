"""OH02. Position, direction, and global reference corrections on the same token scores."""
import numpy as np
from normaltray.rule import contrast

# Preserve exact ties under all reductions, including subtraction of common offsets.
UNIT=2**24
DEN=12*15*2

def packed(rows):
    z=np.stack([[contrast(r,k) for k in ('mean4','full16')] for r in rows])
    f=z*UNIT
    assert f.shape==(len(rows),2,15,2) and np.abs(f).max()<2**32
    assert np.all(f==np.rint(f))
    return f.astype('int64')

def mix(z,mask):
    assert z.ndim==4 and z.shape[1:]==(2,15,2)
    return z[:,mask.astype(int),np.arange(15),:]

def references(fit,mask):
    assert fit.shape==(12,2,15,2) and mask.shape==(15,)
    x=mix(fit,mask)
    yield 'raw',0,0
    for op in ('mean','max'):
        def stat(a,axis):
            if op=='max':return a.max(axis=axis)*DEN
            m=int(np.prod([a.shape[j] for j in axis]))
            assert DEN%m==0
            return a.sum(axis=axis)*(DEN//m)
        # Calibrate on the allocation actually used for 'one' and 'type'.
        yield 'one_'+op,0,stat(x,(0,1,2))
        yield 'type_'+op,0,stat(x,(0,1))
        yield 'width_'+op,0,stat(fit,(0,2))[mask.astype(int)]
        base=stat(fit,(0,)) # two widths x fifteen slots x two directions
        for j in range(15):
            offset=base[mask.astype(int),(np.arange(15)+j)%15]
            yield ('slot_' if j==0 else 'shift_')+op,j,offset

def summarize(train,test,truth):
    # truth = (slot,direction) for singles, (-1,-1) for normal
    normal=truth[:,0]<0
    normal_scores=test[normal].max(axis=(1,2))
    x=test[~normal]
    slots,d=truth[~normal].T
    assert ((0<=slots)&(slots<15)&(0<=d)&(d<2)).all()
    j=np.arange(len(x))
    target=x[j,slots,d]
    good=(x[j,:,d]>=target[:,None]).sum(axis=1)==1
    both=(x>=target[:,None,None]).sum(axis=(1,2))==1
    high=x.max(axis=(1,2))
    pair=(high[:,None]>normal_scores)+.5*(high[:,None]==normal_scores)
    out=dict(locate0=int(good[d==0].sum()),locate2=int(good[d==1].sum()),
             joint0=int(both[d==0].sum()),joint2=int(both[d==1].sum()),
             joint=int(both.sum()),auc=float(pair.mean()))
    for name,t in [('fit',train.max()),('post',normal_scores.max()),('zero',0)]:
        trigger=high>t
        out.update({name+'_cut':float(t/(DEN*UNIT)),name+'_fp':int((normal_scores>t).sum()),
                    name+'_tp':int(trigger.sum()),name+'_joint':int((trigger&both).sum())})
    assert out['post_fp']==0 and out['joint']<=out['locate0']+out['locate2']
    return out

def evaluate(fit,test,truth,mask):
    a,b=[mix(z,mask)*DEN for z in (fit,test)]
    rows=[]
    for k,shift,offset in references(fit,mask):
        s=summarize(a-offset,b-offset,truth)
        if k.startswith('one_'):
            assert all(s[t]==rows[0][t] for t in s if '_cut' not in t and not t.startswith('zero_'))
        if k.startswith('type_'):
            assert all(s[t]==rows[0][t] for t in ('locate0','locate2'))
        rows.append(dict(mode=k,shift=shift,**s))
    return rows

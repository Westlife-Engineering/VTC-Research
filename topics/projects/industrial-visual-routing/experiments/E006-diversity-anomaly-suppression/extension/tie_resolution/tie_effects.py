"""Exact AP accounting within original equal, nearby and separated score blocks."""
import itertools
import numpy as np


HEAD=('raw','high_first','high_last','actual','rounded_old','rounded_new',
      'sole_equal','sole_near','sole_far','joint_equal','joint_near','joint_far')
PACK=('score','low_neg','low_pos','high_neg','high_pos','raw','high_first','high_last')
MOVES=('join_neg','join_pos','leave_neg','leave_pos')
PARTS=('equal','near','far')
POS=('raw','actual','joint_equal','joint_near','joint_far')
# Row j is the set of effects to apply, from 000 to 111. Column m is an effect.
TAGS=((np.arange(8)[:,None]>>np.arange(3))&1)
MIX=np.zeros((3,8))
for path in itertools.permutations(range(3)):
    prev=0
    for k in path:
        current=prev|(1<<k)
        MIX[k,prev]-=1./6.
        MIX[k,current]+=1./6.
        prev=current


def check(b,why):
    if not b:
        raise ValueError(why)


def ap(y,x):
    """Method independent of the positive-wise counter: process each score tie once."""
    order=np.argsort(-x,kind='stable')
    s=x[order]
    ends=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(x)-1]
    true=np.cumsum(y[order])[ends]
    return np.dot(np.diff(true,prepend=0)/true[-1],true/(ends+1))


def grouped(y,h,x):
    keys,ids=np.unique(-x,return_inverse=True)
    groups=np.bincount(4*ids+2*h+y,minlength=4*len(keys)).reshape(-1,4)
    n=groups.sum(1)
    t=groups[:,1]+groups[:,3]
    p=t.cumsum()
    q=n.cumsum()
    def apart(high):
        a=groups[:,2*high+1]
        b=groups[:,2*high]+a
        top=np.divide(p-t+a,q-n+b,out=np.zeros(len(q)),where=b>0)
        return (top*a+(t-a)*p/q)/p[-1]
    base=t*p/q/p[-1]
    return np.column_stack((-keys,groups,base,apart(1),apart(0)))


def sh_values(base,counts):
    """Counts refer to membership in a particular positive's precision denominator."""
    q=base[:,None]+TAGS@(counts[:,:,:2]-counts[:,:,2:])
    check(q.min()>=0 and (q[:,:,1]>0).all(),'impossible marginal ranks')
    s=q[:,:,1]/q.sum(2)
    # Centering before multiplying ensures exact zeros if nothing changes.
    return s,(s-s[:,:1])@MIX.T


def evaluate(y,h,x,shift):
    check(y.dtype==np.int64 and h.dtype==np.int64 and y.shape==h.shape==x.shape,'unexpected input')
    check(0<y.sum()<len(x) and np.isfinite(x).all() and np.isfinite(shift),'invalid scores')
    y0=(y==1)
    add=x+h*shift
    rounded=np.rint(x*8)
    check(np.max(np.abs(x-rounded/8.))<=5.e-7,'raw spacing assumption')
    groups=grouped(y,h,x)
    equal=groups[:,5:].sum(0)
    old=x[None,:]-x[y0,None]
    left=old>=0
    right=add[None,:]>=add[y0,None]
    ix,jx=np.nonzero(left^right)
    check((h[y0][ix]!=h[jx]).all(),'same-side shift reordered a sample')
    levels=np.where(old[ix,jx]==0,0,1+(np.abs(old[ix,jx])>1e-6).astype(int))
    check(np.array_equal(levels==2,rounded[jx]!=rounded[y0][ix]),'near bands')
    change=np.bincount(12*ix+4*levels+2*left[ix,jx]+y[jx],minlength=int(y.sum())*12)
    counts=change.reshape(-1,3,4)
    base1=np.count_nonzero(left[:,y0],axis=1)
    base=np.column_stack((left.sum(1)-base1,base1))
    all_values,components=sh_values(base,counts)
    out=all_values.mean(0)
    exact=ap(y,add)
    target=equal[1 if shift>0 else 2 if shift<0 else 0]
    check(max(abs(out[0]-equal[0]),abs(out[1]-target),abs(out[-1]-exact),
              abs(components.sum()/y.sum()+equal[0]-exact),abs(ap(y,x)-out[0]))<2.e-14,'AP identity')
    heads=np.r_[equal,exact,ap(y,rounded),ap(y,np.rint(add*8)),out[[1,2,4]],components.mean(0)]
    return heads,groups,counts,np.column_stack((all_values[:,[0,-1]],components))/y.sum()

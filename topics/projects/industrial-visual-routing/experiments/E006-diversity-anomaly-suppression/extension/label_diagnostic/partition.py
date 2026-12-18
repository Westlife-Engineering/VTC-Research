"""Endpoint assignment diagnostics conditional on true classes. Never used for prediction."""
import numpy as np
from common6 import require

NAMES=('product','binary','subtype','observed')
GROUPS=('normal','micro','other')
PAIRS=('LL','LH','HL','HH')
OUTCOMES=('micro_tp','fp','tp','auroc')


def marginal(labels,high):
    """Rows of endpoint probability per image, unconditional and under two successive constraints."""
    require(len(labels)==len(high)>1 and labels.ndim==high.ndim==1 and high.dtype==np.bool_ and
            np.isin(labels,(0,1,2)).all() and 0<(labels>0).sum()<len(labels),'bad test panel')
    x=np.empty((4,len(labels)))
    x[0]=high.mean()
    for i,block in enumerate((labels>0,labels),1):
        for label in np.unique(block):
            idx=block==label
            x[i,idx]=high[idx].mean()
    x[-1]=high
    require(np.allclose(x.sum(1),high.sum(),atol=1.e-10,rtol=0),'high counts')
    return np.stack((1.-x,x),axis=-1)


def win_sums(pos,neg,neg_weights):
    """Wins by each positive against each normal subgroup, half credit for ties."""
    order=np.argsort(neg,kind='stable')
    lo=np.searchsorted(neg[order],pos,'left')
    hi=np.searchsorted(neg[order],pos,'right')
    prefix=np.column_stack((np.zeros(len(neg_weights)),np.cumsum(neg_weights[:,order],axis=1)))
    return .5*(prefix[:,lo]+prefix[:,hi])


def pairs(values,labels,prob):
    """AUC contributions of positive and normal endpoint choices LL, LH, HL, HH.

    Within-class sampling makes the two labels independent. Under unrestricted
    assignment a pair instead follows the finite-population law, without replacement.
    """
    pos,neg=labels>0,labels==0
    count=int(pos.sum())*int(neg.sum())
    n=len(pos)
    masses=np.zeros((4,4))
    wins=np.zeros_like(masses)
    for i in range(2):
        for j in range(2):
            col=2*i+j
            a,b=values[pos,i],values[neg,j]
            pw,nw=prob[:,pos,i].copy(),prob[:,neg,j].copy()
            masses[:,col]=pw.sum(1)*nw.sum(1)
            pw[0]=1.
            nw[0]=1.
            wins[:,col]=(pw*win_sums(a,b,nw)).sum(1)
            # Correct the population row, keeping pair counts in expected test pairs.
            h=int(prob[-1,:,i].sum())
            m=int(prob[-1,:,j].sum())-int(i==j)
            mass=(h*m)/(n*(n-1))
            masses[0,col]=mass*count
            wins[0,col]*=mass
    require(np.allclose(masses.sum(1),count,rtol=0,atol=1.e-7) and
            np.allclose(masses[1:],masses[-1],rtol=0,atol=1.e-7) and
            np.all(wins>=0.) and np.all(wins<=masses+1.e-7),'wrong pair counts')
    return masses/count,wins/count


def evaluate(values,labels,high,alarms):
    """alarms[0] is the native finite cutoff, [1] is the CDF integrated over rearranged calibration."""
    prob=marginal(labels,high)
    require(values.shape==(len(labels),2) and np.isfinite(values).all() and
            alarms.shape==(2,*values.shape) and np.all((alarms>=0.)&(alarms<=1.)),'panel shape')
    mass,wins=pairs(values,labels,prob)
    flags=np.einsum('sij,cij->csi',prob,alarms)
    results=np.stack([flags[:,:,m].sum(-1) for m in (labels==1,labels==0,labels>0)]
                     +[np.broadcast_to(wins.sum(1),(2,4))],axis=2)
    require(np.max(np.abs(np.diff(results[:,1:,1],axis=1)[:,:1]))<1.e-10 and
            np.max(np.abs(results[0,:,3]-results[1,:,3]))==0.,'inconsistent diagnostic')
    return results,mass,wins


def decompose(result):
    """Split observed minus product random along both orders of normal calibration."""
    same=result[0]
    shuffled=result[1]
    pre=same[0]-shuffled[0]
    post=same[-1]-shuffled[-1]
    # Preserve both paths. Average their component effects for the order-symmetric split.
    first=np.vstack((pre,np.diff(same,axis=0)))
    last=np.vstack((post,np.diff(shuffled,axis=0)))
    delta=same[-1]-shuffled[0]
    require(np.allclose(first.sum(0),delta,rtol=0,atol=1.e-10)
           and np.allclose(last.sum(0),delta,rtol=0,atol=1.e-10),'path identity')
    return first,last,(first+last)/2.

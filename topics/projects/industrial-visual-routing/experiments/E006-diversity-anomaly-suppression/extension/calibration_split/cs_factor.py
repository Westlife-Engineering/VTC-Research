"""Response-source decompositions. Label-defined swaps are diagnostics only."""
from itertools import permutations
import numpy as np

BLOCKS=('calibration','normal','micro','other')
BITS=tuple(1<<k for k in range(4))
PERMUTATIONS=tuple(permutations(range(4)))


def shapley(values):
    """Input is (...,16,metrics) in binary subset order. Preserve all paths in values."""
    assert values.shape[-2]==16
    output=np.zeros(values.shape[:-2]+(4,values.shape[-1]))
    for order in PERMUTATIONS:
        key=0
        for j in order:
            k=key|BITS[j]
            output[...,j,:]+=values[...,k,:]-values[...,key,:]
            key=k
    output/=len(PERMUTATIONS)
    if not np.allclose(output.sum(axis=-2),values[...,15,:]-values[...,0,:],rtol=0,atol=2e-12):
        raise ValueError('incomplete attribution')
    return output


def hybrids(baseline,routed,b0,b1,y,score):
    """Batched E006 scores, threshold ties and totals for one product."""
    n=len(baseline)
    if baseline.shape!=routed.shape or baseline.shape[1:]!=y.shape or b0.shape!=b1.shape or b0.shape!=(n,):
        raise ValueError('response axes')
    obs=np.empty((n,16,6))
    ties=np.empty((n,16,3),np.int32)
    for c in range(0,16,2):
        u=np.where((c & (2<<y))>0,routed,baseline)
        for side,threshold in enumerate((b0,b1)):
            if side==0:
                obs[:,c]=np.vstack([score(u[k:k+64],threshold[k:k+64],y)for k in range(0,n,64)])
            else:
                obs[:,c+1]=obs[:,c]
                pred=u>threshold[:,None]
                obs[:,c+1,:3]=np.stack([pred[:,m].sum(1)for m in (y==1,y==0,y>0)],axis=1)
            same=u==threshold[:,None]
            ties[:,c+side]=np.stack([same[:,y==i].sum(1)for i in range(3)],1)
    effects=shapley(obs)
    if (not np.all(effects[:,0,3:]==0)or not np.all(effects[:,1,[0,2]]==0)
            or not np.all(effects[:,2:,1]==0) or not np.all(effects[:,3,0]==0)
            or not np.allclose(effects[:,3,5],0,atol=1.e-12,rtol=0)):
        raise ValueError('incompatible response sources')
    return obs,ties,effects

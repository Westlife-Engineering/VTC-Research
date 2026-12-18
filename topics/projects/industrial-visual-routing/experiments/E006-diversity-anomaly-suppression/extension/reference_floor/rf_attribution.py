"""P27b. Attribute changes in the margin over the strongest of 24 matched controls."""
import numpy as np

EPS=1.e-14
BITS=('micro','fp','auc','ap')
COLS=(0,1,3,4)
CONTRIBUTIONS=('observed','calibration','test','interaction','new_reference','net')


def leaders(values,control_count=24):
    """All exact co-leaders; minimization of fp is the only negative direction."""
    controls=values[:,:,1:,:control_count]
    directions=np.array((1,-1,1,1))
    ref=controls[:,COLS]*directions[None,:,None,None]
    fixed=ref[0,:,0].max(-1)
    exact=ref[0,:,0]==fixed[:,None]
    ceiling=ref.max(-1)
    free=ref==ceiling[...,None]
    restricted=np.where(exact[None,:,None],ref,-np.inf).max(-1)
    at_start=(ref==restricted[...,None])&exact[None,:,None]
    return free,at_start,ceiling,restricted


def rules(values,k,control_count=24):
    dyn,static,best,first=leaders(values,control_count)
    z=values[:,COLS,1:]*np.array([1,-1,1,1])[None,:,None,None]
    margins=z-best[...,None]
    original=z-first[...,None]
    if k:
        success=margins[:,3]>0
        same=original[:,3]>0
        return (success,success,same),margins
    def test(m):
        return (m[:,0]>0)&(m[:,1]>=0)&(m[:,2]>=-EPS)
    only_fp=(margins[:,0]>0)&(original[:,1]>=0)&(margins[:,2]>=-EPS)
    return (test(margins),only_fp,test(original)),margins


def false_alarms(values,products,control_count=24):
    """Point-in-time selection is global. Split a tie uniformly for the breakdown."""
    dyn,static,best,first=leaders(values,control_count)
    p=products[:,:,1,1:]
    def reference(mask):
        weights=mask[:,1]/mask[:,1].sum(-1,keepdims=True)
        return np.einsum('pmra,mra->pmr',p[:,:,:,:control_count],weights)
    adaptive=reference(dyn)
    fixed=reference(static)
    assert np.allclose(adaptive.sum(0),-best[:,1])and np.allclose(fixed.sum(0),-first[:,1])
    assert np.array_equal(adaptive[:,0],fixed[:,0])
    return fixed,adaptive


def decomposition(fp,original,moving):
    """Decompose fp in excess of the best, for one candidate. Positive differences hurt."""
    relative=fp-original
    change=moving-original
    observed=relative[:,0]
    cal=relative[:,1]-observed
    test=relative[:,2]-observed
    cross=relative[:,3]-observed-cal-test
    result=np.stack((observed,cal,test,cross,-change[:,3],fp[:,3]-moving[:,3]),-1)
    if not np.allclose(result[:,:,:-1].sum(-1),result[:,:,-1],rtol=0,atol=5.e-12):
        raise ValueError('interaction')
    return result

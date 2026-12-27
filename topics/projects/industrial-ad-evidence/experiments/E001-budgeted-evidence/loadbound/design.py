"""DINO21. Fit-only per-product limits for an exact binary early exit."""
import numpy as np

LEVELS = np.arange(13)/8
METHODS = ("sym","veto")
BUDGETS = (4,5,6,8)
TAIL = {"far":(2,), "g2":(1,), "dual":(5,6)}
VIEWS = {"far":"784b12f","g2":"784b12","dual":"588b11_12"}
ORIGINAL = {k:"280b12."+v+".r15.need" for k,v in VIEWS.items()}
FIRST = "280b12"
FIXED = "588b12"


def units(train):
    """(..., channels, samples). Population std per channel."""
    m = train.mean(-1,keepdims=True)
    s = train.std(-1,keepdims=True)
    assert np.all(s>1.e-8)
    return m,s


def values(raw,mu,sd):
    z = (raw-mu)/sd
    return z[...,0,:],z[...,1:,:].mean(-2)


def bound(x,y,d,u):
    return np.minimum(np.maximum((x+y)/2,x-d),x+u)


def needed(x,t,d,u):
    return (x-d<=t)&(x+u>t)


def counts(train):
    """Batch × channel × 16. No external statistics, examples or metadata."""
    n,c,t = train.shape
    assert c in (2,3) and t==16
    x,y = values(train,*units(train))
    # Gather exactly the other 15, recomputing both moments on those rows.
    other = np.tile(np.arange(t),(t,1))[~np.eye(t,dtype=bool)].reshape(t,t-1)
    rest = train[:,:,other].swapaxes(1,2)
    m,s = units(rest)
    ox,oy = values(rest,m,s)
    hx,_ = values(train.swapaxes(1,2)[...,None],m,s)
    fit = np.empty((2,len(LEVELS),n),np.int8)
    loo = np.empty_like(fit)
    for j,u in enumerate(LEVELS):
        for k,d in enumerate((u,1.5)):
            cut = bound(x,y,d,u).max(-1,keepdims=True)
            fit[k,j] = needed(x,cut,d,u).sum(-1)
            top = bound(ox,oy,d,u).max(-1)
            loo[k,j] = needed(hx[...,0],top,d,u).sum(-1)
    assert not fit[0,0].any() and not loo[0,0].any()
    return fit,loo


def choose(fit,loo,style,budget):
    k = METHODS.index(style)
    ok = (fit[k]<=budget)&(loo[k]<=budget)
    bad = ~ok.any(0)
    ix = np.where(ok,np.arange(len(LEVELS))[:,None],0).max(0)
    u = LEVELS[ix]
    d = u if k==0 else np.where(bad,0.,1.5)
    j = np.arange(len(ix))
    stats = [np.where(bad,0,v[k,ix,j]) for v in (fit,loo)]
    assert max(q.max() for q in stats)<=budget
    return d,u,*stats,bad


def proposals(train,grid=False):
    fit,loo = counts(train)
    n = len(train)
    for k,style in enumerate(METHODS):
        for budget in BUDGETS:
            yield style+str(budget),choose(fit,loo,style,budget)
        if grid:
            for j,u in enumerate(LEVELS):
                d = u if k==0 else 1.5
                yield style+"_"+str(j).zfill(2),(np.full(n,d),np.full(n,u),
                                                    fit[k,j],loo[k,j],np.zeros(n,bool))


def evaluate(raw,train,cut,d,u):
    """raw includes all scores for counterfactual auditing only."""
    moments = units(train)
    x,y = values(raw,*moments)
    xt,yt = values(cut,*moments)
    z = bound(x,y,d,u)
    t = bound(xt,yt,d,u).max(-1,keepdims=True)
    use = needed(x,t,d,u)
    # Where called, the unclipped mean and bounded score make the same
    # binary decision. When skipped, there is no need to access y.
    pred = np.where(use,(x+y)/2,x)>t
    assert np.array_equal(pred,z>t)
    return x,z,t,use,pred

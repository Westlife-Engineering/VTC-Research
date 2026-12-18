"""Equal numbers of exchanges against the same receiver images. No labels in selection."""
import numpy as np
from common6 import require

V=0
S=6
SELECTION=('random','matched')
DIRECTIONS=('both','to_s','from_s')
TARGETS=('V','X')
STAT=('auroc','ap')


def match(a,b,r):
    """Minimum sum of absolute distances at every cardinality by ordered matching.

    Pairing crossing segments in sorted 1-D data cannot decrease the L1 cost.
    Equal-cost paths prefer match, then skip on the V side, then skip on X.
    """
    a=np.asarray(a,dtype=int)
    b=np.asarray(b,dtype=int)
    require(len(np.unique(np.r_[a,b]))==len(a)+len(b) and np.isfinite(r).all(),'repeated match')
    a=a[np.lexsort((a,r[a]))]
    b=b[np.lexsort((b,r[b]))]
    n,m=len(a),len(b)
    size=min(n,m)
    cost=np.full((n+1,m+1,size+1),np.inf)
    move=np.zeros_like(cost,dtype=np.int8)
    cost[:,:,0]=0.
    for i in range(1,n+1):
        for j in range(1,m+1):
            choices=np.stack((cost[i-1,j-1,:-1]+abs(r[a[i-1]]-r[b[j-1]]),
                              cost[i-1,j,1:],cost[i,j-1,1:]))
            cost[i,j,1:]=choices.min(0)
            move[i,j,1:]=choices.argmin(0)
    pairs={}
    for k in range(1,size+1):
        i,j=n,m
        items=[]
        while len(items)<k:
            require(i>0 and j>0,'incomplete matching')
            side=move[i,j,k-len(items)]
            if side==0:
                items.append((a[i-1],b[j-1]))
            i-=int(side!=2)
            j-=int(side!=1)
        left,right=np.asarray(items[::-1]).T
        require(abs(np.abs(r[left]-r[right]).sum()-cost[n,m,k])<1.e-8,'cost identity')
        pairs[k]=(left.copy(),right.copy())
    return pairs


def strata(choice,eligible,bins):
    require(choice.shape==eligible.shape and eligible.dtype==np.bool_ and bins.shape==(20,) and
            np.isin(choice,np.arange(20)).all(),'bad routing')
    v=np.flatnonzero(eligible&(choice==V))
    s=np.flatnonzero(eligible&(choice==S))
    x=np.flatnonzero(eligible&(choice!=V)&(choice!=S)&(bins[choice]==bins[V]))
    return v,s,x


def sample(v,s,x,match_table,rng,k,kind,reps):
    require(0<k<=min(len(v),len(s)) and kind in SELECTION and reps>0,'unsupported dose')
    def draw(a):
        return rng.permuted(np.broadcast_to(a,(reps,len(a))),axis=1)[:,:k]
    receivers=draw(s)
    if kind=='random':
        left=draw(v)
        right=draw(x) if k<=len(x) else np.full((reps,k),-1)
    else:
        left,right=[np.broadcast_to(y,(reps,k)) for y in match_table[k]]
    out=np.stack((left,right,receivers),axis=1).astype(np.int16)
    require(np.all(np.diff(np.sort(out[:,[0,2]],axis=2),axis=2)>0) and
            ((out[:,1]==-1).all() or np.all(np.diff(np.sort(out[:,1],axis=1),axis=1)>0)),
            'duplicate sender or recipient')
    return out


def exchange(choice,idx,target,which):
    n=len(choice)
    require(which in DIRECTIONS and target in TARGETS and idx.ndim==3 and idx.shape[1]==3,'direction')
    src=idx[:,TARGETS.index(target)]
    dst=idx[:,2]
    require(src.min()>=0 and dst.min()>=0 and (choice[dst]==S).all() and (choice[src]!=S).all()
            and ((choice[src]==V) if target=='V' else (choice[src]!=V)).all(),'bad endpoint')
    selections=np.broadcast_to(choice,(len(idx),n)).copy()
    pos=np.arange(len(idx))[:,None]
    if which!='from_s':
        selections[pos,src]=S
    if which!='to_s':
        selections[pos,dst]=choice[src]
    require(((selections!=choice).sum(1)==src.shape[1]*(2 if which=='both' else 1)).all(),'not paired')
    if which=='both':
        require((np.sort(selections,axis=1)==np.sort(choice)).all(),'nonconserving')
    return selections


def score(x,labels):
    """Each positive's contribution to AUROC and AP, normalized by total positives."""
    n,N=x.shape
    require(labels.shape==(N,) and np.isin(labels,(0,1,2)).all() and np.isfinite(x).all(),'scores')
    q=labels>0
    p=int(q.sum())
    normal=N-p
    require(normal*p>0,'two classes')
    ix=np.argsort(-x,axis=1,kind='stable')
    ranked=np.take_along_axis(x,ix,axis=1)
    starts=np.column_stack((np.ones(n,bool),ranked[:,1:]!=ranked[:,:-1]))
    block=starts.cumsum(1)-1
    groups=block+np.arange(n)[:,None]*N
    counts=[np.bincount(groups[m[ix]],minlength=n*N).reshape(n,N) for m in (q,~q)]
    hit,miss=[h.cumsum(1) for h in counts]
    value=np.stack(((normal-miss+.5*counts[1])/normal,hit/(hit+miss)),axis=2)
    # Scatter from rank positions back to the product's image order.
    total=np.empty_like(value)
    total[np.arange(n)[:,None],ix]=value[np.arange(n)[:,None],block]
    total*=q[None,:,None]/p
    return total.sum(1),total


def probes(scores,base,result,base_parts,y,targets,cut):
    """Contribution changes on sender, receiver and all other images."""
    n=len(scores)
    rows=np.arange(n)[:,None]
    z=(scores>cut).astype(int)-(base[None]>cut)
    diff=result-base_parts[None]
    ends=[]
    for i in targets:
        v=np.column_stack(((y[i]>0).sum(1),(y[i]==0).sum(1),
                        diff[rows,i].sum(1),(z[rows,i]*(y[i]==0)).sum(1)))
        ends.append(v)
    all_rows=np.column_stack((np.full(n,(y>0).sum()),np.full(n,(y==0).sum()),
                              diff.sum(1),z[:,y==0].sum(1)))
    other=all_rows-ends[0]-ends[1]
    require((other[:,:2]>=0).all() and (other[:,-1]==0).all(),'unrelated alarm changed')
    return np.stack([*ends,other],axis=1)

"""NV02 exact counts, top-1 discrimination and explicit one-of-each prior."""
import re
import numpy as np

def target(two,zero):
    assert two!=zero and min(two,zero)>=1 and max(two,zero)<=15
    return [2 if i==two else 0 if i==zero else 1 for i in range(1,16)]

def parse(a):
    s=a['raw'].strip()
    return int(s) if a['stop']=='eos' and re.fullmatch('[0-9]',s) else -1

def choose(z):
    # Each column is relative to count 1, the assumed background class.
    a=z[:,2]-z[:,1]
    b=z[:,0]-z[:,1]
    d=a[:,None]+b[None,:]
    np.fill_diagonal(d,-np.inf)
    opt=np.argwhere(d==d.max())
    if len(opt)==1:return tuple(int(k+1) for k in opt[0])
    return (None,None)

def rank(vals,k):
    v=vals[k-1]
    others=np.delete(vals,k-1)
    wins=int((v>others).sum())
    ties=int((v==others).sum())
    return wins,ties,int(wins==14),int(wins+ties==14 and ties>0)

def one(actual,z,two,zero):
    assert len(actual)==15 and z.shape[0]==15 and z.shape[1]>=3 and np.isfinite(z).all()
    gold=target(two,zero)
    def sole(t):
        return actual.index(t)+1 if actual.count(t)==1 else None
    pred=[sole(2),sole(0)]
    c=choose(z)
    wins2,ties2,max2,joint2=rank(z[:,2]-z[:,1],two)
    wins0,ties0,max0,joint0=rank(z[:,0]-z[:,1],zero)
    return dict(n0=actual.count(0),n1=actual.count(1),n2=actual.count(2),invalid=actual.count(-1),
        other=sum(x>2 for x in actual),h0=int(actual[zero-1]==0),h1=sum(a==b==1 for a,b in zip(actual,gold)),
        h2=int(actual[two-1]==2),sole0=int(pred[1]==zero),sole2=int(pred[0]==two),
        generated=int(pred==[two,zero]),all15=int(actual==gold),ordered=int(c==(two,zero)),
        exchanged=int(c==(zero,two)),nonunique=int(None in c),wins2=wins2,ties2=ties2,top2=max2,tied2=joint2,
        wins0=wins0,ties0=ties0,top0=max0,tied0=joint0,independent=int(max2 and max0))

def score(records,truth):
    if len(records)==1:records=records*15
    assert len(records)==15
    return one([parse(a) for a in records],np.array([a['scores'] for a in records]),*truth)

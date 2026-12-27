"""OK01 paired diagnostics. All arrays are ordered product, state, replicate, answer order."""
from itertools import combinations
import numpy as np

from amend.design import parse,desired,spec,LETTERS
from queryfields.design import TASKS

MODES = ("bare","period")
ROLES = (*TASKS,"fields","joint_kind","joint_where")
VARY = (("kind","type",2),("where","place",1),("joint","type",2),("joint","place",1))


def letter(k,a,period):
    raw = a["raw"].strip()
    if period and len(raw)==2 and raw[1]=="." and raw[0] in LETTERS:
        a = dict(a,raw=raw[0])
    return parse(k,a)


def compose(pred):
    """Independent fields composed explicitly. Joint answers can be decomposed only if valid."""
    kind,place,joint = [pred[t] for t in TASKS]
    fields = np.where((kind>=0)&(place>=0),2*kind+place,-1)
    return dict(**pred, fields=fields, joint_kind=np.where(joint>=0,joint//2,-1),
                joint_where=np.where(joint>=0,joint%2,-1))


def analyze(data, codes):
    pred = {m:{} for m in MODES}
    first,truth,logits = {},{},{}
    assert len(codes)==len(data)
    for task in TASKS:
        keys = [task+str(j) for j in (0,1)]
        n = spec(keys[0])[3]
        z = np.array([[a[k]["scores"][:n] for k in keys] for a in data],dtype=np.float64)
        assert z.shape==(len(codes),2,n) and np.isfinite(z).all()
        z[:,1] = z[:,1,::-1].copy()
        logits[task] = z
        first[task] = np.where((z==z.max(-1,keepdims=True)).sum(-1)==1,z.argmax(-1),-1)
        truth[task] = np.array([[desired(k,int(t)) for k in keys] for t in codes])
        for m in MODES:
            pred[m][task] = np.array([[letter(k,a[k],m=="period") for k in keys] for a in data])
    return dict(pred={m:compose(p) for m,p in pred.items()}, first=compose(first),
                truth=compose(truth), logits=logits)


def pair_index(cats,codes,bit):
    ij = [(i,j) for i,j in combinations(range(len(cats)),2)
          if cats[i]==cats[j] and (codes[i]^codes[j])==bit]
    return np.asarray(ij,dtype=int).T


def signal(data,key,ii,jj):
    """OF01 relative difference. Average signs over orders, never pool words across questions."""
    z = data["logits"][key]
    t = data["truth"][key][:,0]
    a,b = t[ii],t[jj]
    assert np.all(a!=b)
    gap = ((z[ii,:,a]-z[ii,:,b])-(z[jj,:,a]-z[jj,:,b]))/2
    rank = (gap>0)+.5*(gap==0)
    return gap,rank


def pair_stats(data,key,ii,jj):
    gap,rank = signal(data,key,ii,jj)
    t = data["truth"][key]
    out = dict(pairs=len(ii), n=gap.size, gap=gap.mean(), rank=rank.mean(), ties=int((gap==0).sum()),
               order0=rank[:,0].mean(),order1=rank[:,1].mean(),
               two_wins=int((gap>0).all(1).sum()),two_losses=int((gap<0).all(1).sum()))
    for mode in MODES:
        p = data["pred"][mode][key]
        hit = p==t
        both = hit[ii]&hit[jj]
        out.update({mode+"_both":int(both.sum()),mode+"_both_orders":int(both.all(1).sum()),
                    mode+"_change":int((p[ii]!=p[jj]).sum())})
    return out,rank.mean(1)


def sampling(nprod=6,seed=2481,reps=4096):
    """Same original-image bootstrap draws feed all arms, both axes and both presentation orders."""
    n = nprod*4*3
    ids = np.arange(n).reshape(-1,3)
    return (ids[:,0][None,:,None]+np.random.default_rng(seed).integers(0,3,(reps,nprod*4,3))).reshape(reps,n)


def rank_draw(values,ii,jj,idx):
    # Changing one member changes all pairs containing it, including multiplicities on resampling.
    table = np.full((idx.shape[1],)*2,np.nan)
    table[ii,jj] = table[jj,ii] = values
    delta = table[idx[:,ii],idx[:,jj]].mean(1)
    assert np.isfinite(delta).all()
    return delta


def bounds(obs,dist,per_product):
    lo,hi = np.percentile(dist,[2.5,97.5])
    x = np.asarray(per_product)
    assert np.isclose(x.mean(),obs)
    loo = (x.sum()-x)/(len(x)-1)
    return dict(delta=obs,lo=lo,hi=hi,least=loo.min(),most=loo.max(),
                positive=int((x>1e-10).sum()),negative=int((x< -1e-10).sum()))

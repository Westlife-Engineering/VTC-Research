"""Paired contrasts for disjoint quartets. Rows ordered by product, replicate, cell."""
import numpy as np

from queryfields.design import TASKS
from queryfields.measure import compose,signal

OUTPUTS = (*TASKS,"fields")
COMPARISONS = (("add","mean"),("add","flip"),("add","target"),
               ("add","type"),("add","side"),("add","invert"))


def pairs(ix,bit):
    """Within each quartet, change exactly the chosen bits with all four targets present."""
    grid = np.asarray(ix).reshape(-1,4)
    assert np.array_equal(grid,grid[:,:1]+np.arange(4)) and (grid[:,0]%4==0).all()
    assert bit in (1,2,3)
    a = np.array([j for j in range(4) if j<(j^bit)])
    return grid[:,a].ravel(),grid[:,a^bit].ravel()


def unique(z):
    return np.where((z==z.max(-1,keepdims=True)).sum(-1)==1,z.argmax(-1),-1)


def diagnostic(arms):
    """Score-only foil. 'invert' permutes labels, 'neg' negates logits, 'linear' combines logits."""
    a,b,c = [arms[k]["logits"] for k in ("type","side","opposite")]
    for name in ("invert","neg","linear"):
        zs = {}
        for t in TASKS:
            if name=="invert":
                zs[t] = c[t][...,::-1]
            elif name=="neg":
                zs[t] = -c[t]
            else:
                zs[t] = a[t]+b[t]-c[t]
        top = compose({k:unique(z) for k,z in zs.items()})
        arms[name] = dict(logits=zs,first=top,truth=arms["mean"]["truth"])


def choices(data):
    if "pred" in data:
        return data["pred"]["bare"]
    return data["first"]


def rank(data,ix):
    for task,bit in (("kind",2),("where",1),("joint",2),("joint",1),("joint",3)):
        i,j = pairs(ix,bit)
        gap,r = signal(data,task,i,j)
        yield dict(task=task,bit=bit,pairs=len(i),n=r.size,rank=r.mean(),gap=gap.mean(),
                   order0=r[:,0].mean(),order1=r[:,1].mean(),ties=int((gap==0).sum()),
                   both_win=int((gap>0).all(1).sum()),both_loss=int((gap<0).all(1).sum()))


def margins(data,task):
    """Both components of evidence in favor of target against each of the positive neighbors."""
    truth,z = data["truth"],data["logits"]
    def diff(k,bit):
        t = truth[k]
        get = lambda ids: np.take_along_axis(z[k],ids[...,None],axis=-1)[...,0]
        return get(t)-get(t^bit)
    if task=="fields":
        return diff("kind",1),diff("where",1)
    assert task=="joint"
    return diff(task,2),diff(task,1)


def moves(x,y,t):
    """x compared with y. Keep successes and reversals in either order and across both."""
    a,b = x==t,y==t
    u,v = a.all(1),b.all(1)
    return dict(n=t.size,change=int((x!=y).sum()),gain=int((a&~b).sum()),loss=int((b&~a).sum()),
                both_gain=int((u&~v).sum()),both_loss=int((v&~u).sum()))


def disjoint(arms,ix,task):
    t = arms["mean"]["truth"][task][ix]
    values = {k:choices(d)[task][ix] for k,d in arms.items()}
    hit = {k:x==t for k,x in values.items()}
    a,b = hit["type"],hit["side"]
    for k in ("mean","add","flip"):
        x = values[k]
        h = hit[k]
        new = h & ~a & ~b
        yield dict(task=task,arm=k,n=x.size,neither=int((~a&~b).sum()),new=int(new.sum()),
            new_both=int(new.all(1).sum()),beyond_mean=int((new&~hit["mean"]).sum()),
            beyond_invert=int((new&~hit["mean"]&~hit["invert"]).sum()),
            copies_type=int((x==values["type"]).sum()),copies_side=int((x==values["side"]).sum()),
            copies_both=int(((x==values["type"])&(x==values["side"])).sum()),
            invert_agree=int((x==values["invert"]).sum()),linear_agree=int((x==values["linear"]).sum()))


def draws(seed=12027,n=4096):
    """Resample three quartets within each product, keeping every counterfactual together."""
    return (3*np.arange(6)[None,:,None]+np.random.default_rng(seed).integers(0,3,(n,6,3))).reshape(n,-1)


def summarize(delta,idx):
    vals = delta.reshape(18,-1).mean(1)
    p = vals.reshape(6,3).mean(1)
    lo,hi = np.percentile(vals[idx].mean(1),[2.5,97.5])
    return dict(delta=vals.mean(),lo=lo,hi=hi,products_up=int((p>1e-8).sum()),
                products_down=int((p< -1e-8).sum()),quartets_up=int((vals>0).sum()),
                quartets_down=int((vals<0).sum()))


def contrasts(bank):
    idx = draws()
    # 64 minus 256, holding manipulation fixed. Other contrasts use a common width.
    tests = [(w,"add",w,b) for w in (64,256) for b in ("mean","flip","target")]
    tests.extend((64,k,256,k) for k in ("target","add","mean","flip"))
    ix = np.arange(72)
    for w,a,v,b in tests:
        x,y = bank[w][a],bank[v][b]
        head = dict(width=w,arm=a,base_width=v,base=b)
        for k in OUTPUTS:
            h = [choices(d)[k]==d["truth"][k] for d in (x,y)]
            for name,u,z in (("hit",*h),("both",h[0].all(1),h[1].all(1))):
                yield dict(**head,task=k,metric=name,**summarize(u.astype(float)-z,idx))
        for task,bit in (("kind",2),("where",1),("joint",2),("joint",1),("joint",3)):
            i,j = pairs(ix,bit)
            u,z = [signal(d,task,i,j)[1] for d in (x,y)]
            yield dict(**head,task=task,metric="rank"+str(bit),**summarize(u-z,idx))

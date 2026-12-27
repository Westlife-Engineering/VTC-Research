"""DINO31b. Predict compression loss solely from anonymous T16 summaries."""
from itertools import combinations
import numpy as np
from common import OUT,expired,save,parent_file,sha
from scorecard import parents,read,table

def similarity(a,b):
    # A radius enclosing 1,024 pixels per non-overlapping, non-edge center.
    d=a[:,None,:,None]-b[None,:,None,:]
    h=np.exp(-np.sum(d*d,axis=-1)*np.pi/2048.)
    return .5*np.maximum(h[:,:,0,0]+h[:,:,1,1],h[:,:,0,1]+h[:,:,1,0])

def align(a,b):
    z=similarity(a,b)
    n=len(z)
    direct=np.trace(z)/n
    other=(z.sum()-np.trace(z))/(n*(n-1))
    return direct-other,direct

def rank(x):
    return ((x[:,None]>x).astype(float)+.5*(x[:,None]==x)).sum(1)

def gap(x):
    z=np.stack([np.delete(x,i) for i in range(len(x))])
    return np.maximum(0.,(z.max(1)-x)/z.std(1))

def info(a,b):
    x,y=a["dist"],b["dist"]
    v,w=align(a["VH"],b["VH"])
    return dict(space=-v,direct=-w,raw=-align(a["raw"],b["raw"])[0],
      rank=1-np.corrcoef(rank(x),rank(y))[0,1],margin=np.abs(gap(x)-gap(y)).mean(),
      spread=(x.std()/x.mean())/(y.std()/y.mean()))

def main():
    src,=parents()
    params=read(src)
    assets={}
    for code,digest in params["anon"].items():
        path=parent_file(src,code+".npz")
        assert sha(path.read_bytes())==digest
        with np.load(path) as f:
            assets[code]={k:f[k] for k in f.files}
    codes=sorted(assets)
    assert len(codes)==6
    rows=[];locations=[];locked={}
    for b in params["blocks"]:
        expired()
        locked[b]={}
        for j in [-1,*range(16)]:
            keep=np.arange(16)!=j
            obs={c:{s:{typ:f[f"{s}.{b}.{typ}"][keep] for typ in ("VH","median","raw","dist")}
                    for s in params["sides"]} for c,f in assets.items()}
            for s in params["sides"]:
                anchor=784 if s!=784 else 588
                for c in codes:
                    v,w=[align(obs[c][s][m],obs[c][anchor]["raw"])[0] for m in ("VH","median")]
                    loc="VH" if v>=w else "median"
                    if j<0:
                        locked[b].setdefault(str(s),{})[c]=loc
                    locations.append(dict(group=b,drop=j,code=c,side=s,VH=v,median=w,method=loc))
            for a,h in combinations(params["sides"],2):
                key=f"{a}_{h}"
                vals=[info(obs[c][a],obs[c][h]) for c in codes]
                for method in vals[0]:
                    scores=np.array([v[method] for v in vals])
                    assert np.isfinite(scores).all()
                    order=np.argsort(-scores,kind="stable")
                    winners=[codes[i] for i in order[:3]]
                    assert len(set(winners))==3
                    if j<0:
                        locked[b].setdefault(key,{})[method]=winners
                    rows.append(dict(group=b,drop=j,pair=key,method=method,high="/".join(winners),
                                 **dict(zip(codes,scores))))
    table("choices.csv",rows)
    table("locations.csv",locations)
    save("lock.json",locked)
    save("summary.json",dict(project=src,blocks=params["blocks"],sides=params["sides"],codes=codes,
        allocation=sha((OUT/"lock.json").read_bytes()),criteria=list(vals[0]),primary="space,392_784",
        limits="No adjustment to the reference distribution. Three high + three low, per anonymous cohort."))
if __name__=="__main__":
    main()

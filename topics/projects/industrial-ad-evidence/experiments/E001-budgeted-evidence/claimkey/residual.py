"""PZ01b. Do two architectures share the same compression changes or only image response?"""
import numpy as np
from claimkey.score import MODELS,letters,get,finite,centered,contrast
from common import save
from identical.freeze import restore
from scorecard import read,parents,table


def assess(a,b,ya,yb,rows):
    x,y=[(z[:,0]-z[:,1]).reshape(len(z),-1) for z in (a,b)]
    cross=(x*y).sum(1)
    xx=(x*x).sum(1)
    yy=(y*y).sum(1)
    norm=np.sqrt(xx*yy)
    assert xx.sum()>0 and yy.sum()>0
    per=np.divide(cross,norm,where=norm>0,out=np.zeros_like(cross))
    magnitude=(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
    s=np.sign(ya)*np.sign(yb)
    strict=np.abs(ya)>.0625
    ci=np.quantile(per[rows].mean(1),[.025,.975])
    j=int(np.argmax(magnitude))
    return dict(pairs=len(x),flat=int((norm==0).sum()),cos=float(cross.sum()/np.sqrt(xx.sum()*yy.sum())),
        mean_cos=per.mean(),median_cos=np.median(per),lo=ci[0],hi=ci[1],
        positive=int((per>0).sum()),negative=int((per<0).sum()),above_half=int((per>.5).sum()),
        d_same=int((s>0).sum()),d_flip=int((s<0).sum()),d_zero=int((s==0).sum()),
        strong_ref=int(strict.sum()),strong_same=int(((s>0)&strict).sum()),
        largest_mass=float(magnitude[j]/magnitude.sum()),rms_target=np.sqrt(np.mean(x*x)),rms_source=np.sqrt(np.mean(y*y)))


def main():
    ids=parents()
    data=restore(ids[0],"rest")
    assert len(data)==105 and read(ids[3])["inputs"][:3]==ids[:3]
    y=letters(data)
    groups={"all":list(range(105))}
    for i,(d,_) in enumerate(data):
        groups.setdefault(d["task"],[]).append(i)
        groups.setdefault("normal" if d["task"] in ("object","analysis") else "abnormal",[]).append(i)
    z={}
    for m,rid in zip(MODELS,ids[1:3],strict=True):
        jobs=get(rid,"keys.jsonl")
        assert read(rid)["model"]==m and read(rid)["part"]=="rest"
        assert all(r["uid"]==d["uid"] and [e["image"] for e in r["cases"]]==d["digests"]
                   for (d,_),r in zip(data,jobs,strict=True))
        for width in ("full","mean"):
            for t in ("cue","pc"):
                z[m,width,t]=finite([[e["records"][width][t] for e in r["cases"]] for r in jobs])
            score=finite([[np.asarray(e["arms"][width]["scores"])[:,:4] for e in r["cases"]] for r in jobs])
            z[m,width,"raw"]=centered(score)
        for t in ("cue","pc","raw"):
            z[m,"loss",t]=z[m,"full",t]-z[m,"mean",t]
    out=[]
    for g,ix in groups.items():
        boot=np.random.default_rng(3789).integers(len(ix),size=(4096,len(ix)))
        for m in MODELS:
            for src in MODELS:
                for width in ("full","mean","loss"):
                    a=z[m,width,"raw"][ix]
                    ya=contrast(a,y[ix])
                    for t in ("cue","pc","raw"):
                        if t=="raw" and src==m:
                            continue
                        b=z[src,width,t][ix]
                        yb=contrast(b,y[ix])
                        out.append(dict(group=g,target=m,source=src,kind=width,signal=t,
                                        **assess(a,b,ya,yb,boot)))
    table("residual.csv",out)
    save("summary.json",dict(inputs=ids,n=len(data),groups={k:len(v) for k,v in groups.items()}))


if __name__=="__main__":
    main()

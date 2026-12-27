"""PZ. Separate direct A–D score arithmetic from unconstrained first-token readout."""
import sys
from collections import defaultdict
import numpy as np
from common import parent_file,read_jsonl,save,sha
from identical.freeze import restore
from latejoin.score import pair,rows
from scorecard import parents,read,table


MODELS = ("7B","LLaVA7")
SIGNALS = ("pc","cue","random","logit")


def contrast(v,k):
    # v is pair x image x order x four labels. The sign convention matches latejoin.score.
    a=np.take_along_axis(v,k[...,None],axis=3).squeeze(3)
    b=np.take_along_axis(v,k[:,::-1,:,None],axis=3).squeeze(3)
    return np.mean(a-b,axis=1)


def cos(a,b):
    return float((a*b).sum()/np.sqrt(np.square(a).sum()*np.square(b).sum()))


def centered(v):
    return v-v.mean(-1,keepdims=True)


def get(run,filename):
    p=parent_file(run,filename)
    assert sha(p.read_bytes())==read(run)["digest"]
    return read_jsonl(p)


def finite(x):
    z=np.asarray(x,np.float64)
    assert z.shape==(105,2,2,4) and np.isfinite(z).all()
    return z


def letters(data):
    y=[]
    for d,_ in data:
        y.append([["ABCD".index(view["targets"][i]) for view in d["views"]] for i in (0,1)])
    return np.asarray(y,np.int64)


def encode_stats(records,learn,data):
    y=letters(data)
    signals,raw={},{}
    for m,xs in records.items():
        assert len(xs)==len(data)==105
        for k in ("full","mean","none","center","k"):
            raw[m,k]=finite([[np.asarray(z["arms"][k]["scores"])[:,:4] for z in it["cases"]] for it in xs])
        for a in ("full","mean"):
            for s in SIGNALS:
                signals[m,a,s]=finite([[z["records"][a][s] for z in it["cases"]] for it in xs])
                assert np.array_equal(signals[m,a,s],signals[m,a,s].astype(np.float16))
            truth=centered(raw[m,a]-raw[m,"none"])/learn[m]["scale"]
            assert np.max(np.abs(truth-signals[m,a,"logit"]))<.01
        for (d,_),it in zip(data,xs,strict=True):
            assert it["uid"]==d["uid"] and d["digests"]==[z["image"] for z in it["cases"]]
    affinity,direct=[],[]
    for i,m in enumerate(MODELS):
        ref=raw[m,"full"]
        ref_c=ref.argmax(-1)
        ref_g=contrast(ref,y)
        for src in (m,MODELS[1-i]):
            for width in ("full","mean"):
                target=signals[m,width,"logit"]
                for s in SIGNALS:
                    v=signals[src,width,s]
                    ref_diff=target[:,0]-target[:,1]
                    sig_diff=v[:,0]-v[:,1]
                    affinity.append(dict(receiver=m,sender=src,width=width,signal=s,pairs=len(y),
                        rms=np.sqrt(np.mean(v**2)),response_cos=cos(v,target),
                        image_cos=cos(sig_diff,ref_diff),
                        teacher_d_cos=cos(contrast(v,y),contrast(target,y)),
                        sign=np.sum(contrast(v,y)*contrast(target,y)>0)))
                    est=raw[m,"none"]+v*learn[m]["scale"]
                    top=est.argmax(-1)
                    g=contrast(est,y)
                    direct.append(dict(receiver=m,sender=src,width=width,signal=s,answers=y.size,
                        hits=np.sum(top==y),same=np.sum(top==ref_c),four=(top==y).all((1,2)).sum(),
                        d=(g.min(axis=1)>0).sum(),abs_d=np.abs(g).mean(),mae=np.abs(g-ref_g).mean(),
                        projection=(ref_g*g).sum()/(ref_g**2).sum()))
    table("affinity.csv",affinity)
    table("direct.csv",direct)
    table("fit.csv",[dict(model=m,signal=s,dim=learn[m]["dim"],scale=learn[m]["scale"],
                  **learn[m]["stats"][s]) for m in MODELS for s in SIGNALS[:-1]])


def stats(model,items,data,tokens):
    quality,checks,effects=[],[],[]
    groups=defaultdict(list)
    controls=defaultdict(list)
    keys=tuple(items[0]["cases"][0]["arms"])
    for (d,_),item in zip(data,items,strict=True):
        per=pair(d,item,tokens,keys)
        for g in ("all",d["task"],"abnormal" if d["task"] not in ("analysis","object") else "normal"):
            groups[g].append(per)
        for c in item["cases"]:
            for k,v in c["checks"].items():
                controls[k].append(v)
    for g,z in groups.items():
        quality.extend(rows(model,g,z,keys))
    for k,v in controls.items():
        assert len(v)==2*len(data)
        checks.append(dict(model=model,control=k,n=2*len(v),same=sum(z["same"] for z in v),
                           peak=max(z["max_error"] for z in v)))
    comparisons=[("k","none"),("center","k")]
    if "local.full.cue" in keys:
        comparisons.extend([("local.full.cue","center"),("local.full.cue","local.full.pc"),
            ("local.full.cue","local.full.logit"),("local.full.cue","local.full.cue.swap"),
            ("other.full.cue","local.full.cue"),("other.full.cue","other.full.logit"),
            ("other.full.cue","none"),("other.full.cue","mean"),("other.mean.cue","other.full.cue")])
    idx=np.random.default_rng(35182).integers(len(data),size=(4096,len(data)))
    for a,b in comparisons:
        for k in ("mae","hits","same","four","d"):
            z=np.asarray([x[a][k]-x[b][k] for x in groups["all"]])/(4 if k in ("same","hits") else 1)
            lo,hi=np.quantile(z[idx].mean(1),[.025,.975])
            effects.append(dict(model=model,a=a,b=b,metric=k,pairs=len(data),delta=z.mean(),
                                greater=int((z>0).sum()),lower=int((z<0).sum()),lo=lo,hi=hi))
    return quality,checks,effects


def main():
    ids=parents()
    part=sys.argv[1]
    assert part in ("pilot","rest","decode")
    data=restore(ids[0],"pilot" if part=="pilot" else "rest")
    quality,audit,effects=[],[],[]
    records,learn={},{}
    for i,m in enumerate(MODELS):
        sid=ids[i+1]
        h=read(sid)
        assert h["model"]==m and h["inputs"][0]==ids[0]
        assert h["n"]==len(data) and h["part"]==("pilot" if part=="pilot" else "rest")
        xs=get(sid,"keys.jsonl")
        if part=="decode":
            did=ids[i+3]
            g=read(did)
            assert g["inputs"][7:9]==[sid,ids[2-i]] and g["tokens"]==h["tokens"] and g["model"]==m
            for x,y in zip(xs,get(did,"claims.jsonl"),strict=True):
                assert x["uid"]==y["uid"]
                for a,b in zip(x["cases"],y["cases"],strict=True):
                    assert a["image"]==b["image"]
                    for k,v in b["arms"].items():
                        if k=="none":
                            continue
                        assert k not in a["arms"]
                        a["arms"][k]=v
                    a["checks"].update({"blank."+k:v for k,v in b["checks"].items()})
        elif part=="rest":
            assert h["inputs"][6]==ids[3+i]
            learn[m]=read(ids[3+i])
            records[m]=xs
        q,z,w=stats(m,xs,data,h["tokens"])
        quality.extend(q)
        audit.extend(z)
        effects.extend(w)
    if part=="rest":
        encode_stats(records,learn,data)
    table("quality.csv",quality)
    table("audit.csv",audit)
    table("effects.csv",effects)
    save("summary.json",dict(inputs=ids,n=len(data),part=part))


if __name__=="__main__":
    main()

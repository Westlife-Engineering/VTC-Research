"""RB01. Orientation of four-letter image effects. Gold enters only secondary scoring."""
from collections import defaultdict
import numpy as np
from common import parent_file,read_jsonl,save,sha
from crossdensity.compare import measure
from identical.freeze import restore
from scorecard import parents,read,table
from valuebind.cancel import align,repair
from valuebind.core import ALPHABET,ROUTES,OFFSETS,key,views


def across_orders(x):
    # Donor second -> receiver first undoes the +1 move. First -> second applies +1.
    return np.stack((np.roll(x[:,1],-1,-1),np.roll(x[:,0],1,-1)),1)


def project(x,y):
    return (x*y).sum()/(y*y).sum()


def cosine(x,y):
    den=np.linalg.norm(x)*np.linalg.norm(y)
    return (x*y).sum()/den if den else None


def direction(model,kind,arm,x,expected,alternative,opposite):
    def distance(y):
        return np.sqrt(np.mean((x-y)**2,axis=(1,2)))
    de,da,do=map(distance,(expected,alternative,opposite))
    ids=np.random.default_rng(4281).integers(len(x),size=(4096,len(x)))
    lo,hi=np.quantile((da-de)[ids].mean(axis=1),[.025,.975])
    return dict(model=model,test=kind,arm=arm,pairs=len(x),
        cos_expected=cosine(x,expected),cos_alt=cosine(x,alternative),cos_opposite=cosine(x,opposite),
        scale=project(x,expected),rmse_expected=de.mean(),rmse_alt=da.mean(),rmse_opposite=do.mean(),
        adv=(da-de).mean(),lo=lo,hi=hi,win=sum(de<da),loss=sum(de>da),tie=sum(de==da),
        win_both=sum((de<da)&(de<do)))


def directions(model,d):
    for a,w,s in ROUTES:
        arm=key(a,w,s)
        x=d[arm]
        if s:
            ref=d[key(a,w,0)]
            yield direction(model,"value",arm,x,np.roll(ref,s,-1),ref,np.roll(ref,-s,-1))
        elif a!="own":
            ref=d[key("own",w,0)]
            letter,content=ref[:,::-1],across_orders(ref)
            expect,alt=(letter,content) if a=="letter" else (content,letter)
            # Also compare the incorrect inverse content rotation.
            inverse=np.stack((np.roll(ref[:,1],1,-1),np.roll(ref[:,0],-1,-1)),1)
            yield direction(model,"order",arm,x,expect,alt,inverse)


def contrast(arms,base=None):
    x=np.array([a["scores"] for a in arms])[:,:,:4]
    if base is not None:
        x-=np.array([a["scores"] for a in base])[:,:,:4]
    v=x[0]-x[1]
    return v-v.mean(-1,keepdims=True)


def inspect(data,rid,frozen,quality,orient,audit,rescue):
    h=read(rid)
    assert h["inputs"][0]==frozen and h["part"]=="pilot" and h["n"]==len(data)==24
    p=parent_file(rid,"answers.jsonl")
    assert sha(p.read_bytes())==h["digest"]
    px=h["inputs"][3]
    prev=read_jsonl(parent_file(px,"join.jsonl"))
    model=h["model"]
    assert model==read(px)["model"] and h["tokens"]==read(px)["tokens"]
    vectors,metrics,checks=defaultdict(list),defaultdict(list),defaultdict(list)
    for (d,_),item,old in zip(data,read_jsonl(p),prev,strict=True):
        assert d["uid"]==item["uid"]==old["uid"]
        v=views(d["views"][0])
        assert item["prompts"]==[sha(u["prompt"].encode()) for u in v]
        choices=[v[0]["options"][ALPHABET.index(a)] for a in d["views"][0]["targets"]]
        for t in v:
            t["targets"]=[ALPHABET[t["options"].index(c)] for c in choices]
        assert v[0]==d["views"][0] and v[1]["targets"]==[ALPHABET[(ALPHABET.index(a)+1)%4] for a in v[0]["targets"]]
        for im,cur,before in zip(d["digests"],item["cases"],old["cases"],strict=True):
            assert im==cur["image"]==before["image"] and list(cur["arms"])==h["arms"]
            for a in ("full","none","own.both.0","own.k.0"):
                t,b=cur["arms"][a],before["arms"][a]
                checks["original."+a].append((int(t["top"][0]==b["top"][0]),
                                    max(abs(x-y) for x,y in zip(t["scores"][0][:4],b["scores"][0][:4]))))
            t,b=cur["arms"]["base.0"],cur["arms"]["none"]
            checks["split.none"].extend((int(t["top"][j]==b["top"][j]),
                    max(abs(x-y) for x,y in zip(t["scores"][j][:4],b["scores"][j][:4]))) for j in range(2))
        byarm={a:[c["arms"][a] for c in item["cases"]] for a in h["arms"]}
        for a in ("none",*(f"base.{s}" for s in OFFSETS)):
            assert byarm[a][0]==byarm[a][1]
        align(byarm)
        for action in ("cancel","double"):
            assert byarm["base."+action][0]==byarm["base."+action][1]
        full=np.array([t["top"] for t in byarm["full"]])
        for a,ans in byarm.items():
            base=None if a in ("none","full") or a.startswith("base.") else byarm["base."+a.split(".")[-1]]
            vectors[a].append(contrast(ans,base))
            t=measure(v,ans,h["tokens"])
            g=np.array([t["first_order"],t["swap_order"]])
            u=np.array([r["top"] for r in ans])
            ids=np.array([[h["tokens"][ALPHABET.index(z)] for z in view["targets"]] for view in v]).T
            if a=="full":
                ref=g
            metrics[a].append(dict(hits=t["hits"],valid=t["valid"],four=t["four"],same=int((full==u).sum()),
                gain=int(((full!=ids)&(u==ids)).sum()),loss=int(((full==ids)&(u!=ids)).sum()),
                sep=t["sepboth"],abs_d=t["abs_d"],mae_d=np.abs(g-ref).mean()))
    x={a:np.stack(z) for a,z in vectors.items()}
    for a,m in metrics.items():
        cols={k:(np.mean if k in ("abs_d","mae_d") else sum)([z[k] for z in m]) for k in m[0]}
        quality.append(dict(model=model,arm=a,pairs=len(m),answers=4*len(m),**cols,
           v_rms=np.sqrt(np.mean(x[a]**2)),cos_full=cosine(x[a],x["full"]),
           scale_full=project(x[a],x["full"]),mae_full=np.abs(x[a]-x["full"]).mean()))
    orient.extend(directions(model,x))
    rescue.extend(repair(model,x,cosine,project))
    for a,c in checks.items():
        peak=max(t[1] for t in c)
        assert peak<.25
        audit.append(dict(model=model,control=a,n=len(c),same=sum(t[0] for t in c),peak=peak))


def main():
    frozen,tests,*runs=parents()
    assert read(tests)["passed"]==3
    data=restore(frozen,"pilot")
    quality,orient,audit,rescue=[],[],[],[]
    for rid in runs:
        inspect(data,rid,frozen,quality,orient,audit,rescue)
    for f,rows in (("quality",quality),("direction",orient),("audit",audit),("repair",rescue)):
        table(f+".csv",rows)
    save("summary.json",dict(inputs=parents(),pairs=len(data),models=[read(r)["model"] for r in runs]))


if __name__=="__main__":
    main()

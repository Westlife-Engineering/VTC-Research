"""RL01. Summarize the completed pilot only. Behavioral comparisons keep both images and orders together."""
from collections import defaultdict
import numpy as np
from claimkey.score import get
from common import expired,save
from crossdensity.compare import measure
from identical.freeze import restore
from scorecard import parents,read,table


def one(d,cases,arms,tokens):
    out={}
    for a in arms:
        y=[c["arms"][a] for c in cases]
        g=measure(d["views"],y,tokens)
        z=np.array([x["top"] for x in y])
        truth=np.array([[tokens["ABCD".index(t)] for t in v["targets"]] for v in d["views"]]).T
        ok=truth==z
        assert g["hits"]==int(ok.sum())
        margin=np.asarray([g["first_order"],g["swap_order"]])
        if a=="full":
            base=margin
            original=z
            hits=ok
        out[a]=dict(valid=g["valid"],same=int((z==original).sum()),hit=g["hits"],four=g["four"],d=g["sepboth"],
              gain=int((ok&~hits).sum()),loss=int((hits&~ok).sum()),abs_d=g["abs_d"],mae=np.abs(margin-base).mean())
    return out


def main():
    ids=parents()
    panel=restore(ids[0],"pilot")
    assert len(panel)==24
    quality,effects,audit,fit,account=[],[],[],[],[]
    for model,uid in zip(("7B","LLaVA7"),ids[1:3],strict=True):
        info=read(uid)
        assert info["model"]==model and info["part"]=="pilot" and info["inputs"][0]==ids[0]
        data=get(uid,"local.jsonl")
        groups=defaultdict(list)
        checks=defaultdict(list)
        scores=[]
        for (d,rs),row in zip(panel,data,strict=True):
            expired()
            assert row["uid"]==d["uid"] and d["digests"]==[u["image"] for u in row["cases"]]
            for c in row["cases"]:
                scores.append(c["errors"])
                for k,t in c["checks"].items():
                    checks[k].append(t)
                assert list(c["arms"])==info["arms"]
            val=one(d,row["cases"],info["arms"],info["tokens"])
            for g in ("all",d["task"],"normal" if d["task"] in ("object","analysis") else "abnormal"):
                groups[g].append(val)
        for name,s in info["counts"].items():
            account.append(dict(model=model,arm=name,**s))
        for k,t in checks.items():
            audit.append(dict(model=model,control=k,n=2*len(t),same=sum(x["same"] for x in t),
                         max_error=max(x["max_error"] for x in t)))
        errors=np.asarray(scores,dtype=float).sum(0)
        assert np.allclose(errors[0,::2],errors[1,::2])
        for arm,z in zip(("slope","pair"),errors,strict=True):
            fit.append(dict(model=model,arm=arm,kv_energy=z[0],kv_error=z[1],kv_retained=1-z[1]/z[0],
                            kk_energy=z[2],kk_error=z[3],kk_retained=1-z[3]/z[2]))
        for g,per in groups.items():
            for a in info["arms"]:
                stats={k:(np.mean if k in ("abs_d","mae") else np.sum)([t[a][k] for t in per]) for k in per[0][a]}
                quality.append(dict(model=model,group=g,arm=a,pairs=len(per),answers=4*len(per),**stats))
        for a in ("pair","mass","reverse","narrow","wide","pool"):
            for k in ("same","mae","four","hit","d"):
                delta=np.asarray([t["slope"][k]-t[a][k] for t in groups["all"]],float)
                delta/=4 if k in ("same","hit") else 1
                pos=np.random.default_rng(4315).integers(len(delta),size=(4096,len(delta)))
                lo,hi=np.quantile(delta[pos].mean(1),[.025,.975])
                effects.append(dict(model=model,first="slope",second=a,measure=k,n=len(delta),
                               delta=delta.mean(),higher=sum(delta>0),lower=sum(delta<0),lo=lo,hi=hi))
    for name,rows in (("quality",quality),("changes",effects),("fit",fit),("audit",audit),("storage",account)):
        table(name+".csv",rows)
    save("summary.json",dict(inputs=ids,pairs=len(panel),models=2))


if __name__=="__main__":
    main()

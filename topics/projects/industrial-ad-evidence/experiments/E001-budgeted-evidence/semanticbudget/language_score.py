"""OS02. A faithful proxy score and a faithful answer can disagree even with an identical visual tower."""
from itertools import product
import numpy as np

from common import expired,parent_file,read_jsonl,save
from handbook.panel import CHAPTERS,retrieve
from handbook.score import compare,margin,prediction,transitions
from scorecard import dump_metrics,metric,parents,read,table
from semanticbudget.joint import ARMS,POST,PRE,FORMS,KEYS,LIMIT
from semanticbudget.layout import ALL
from semanticbudget.score import observations


def collect(ids):
    uid,rid,grade,lid = ids[:4]
    h = read(lid)
    assert h["inputs"][0]==uid and h["inputs"][2:4]==[rid,grade]
    assert h["keys"]==list(KEYS) and h["arms"]==list(ARMS) and h["cap"]==LIMIT
    q,t,prompts = retrieve(uid)
    route = read_jsonl(parent_file(rid,"routes.jsonl"))
    obs = observations(uid,rid)
    phase = h["phase"]
    checks = h["checks"]
    assert len(checks)==32 and len({(x["arm"],x["category"],x["key"]) for x in checks})==32
    assert len(h["layouts"])==8 and phase in ("pilot","rest")
    raw = read_jsonl(parent_file(lid,"out.jsonl"))
    sel = [g for g,u in enumerate(q) if u["split"]==phase]
    assert len(sel)==h["n"]==len(raw)==(32 if phase=="pilot" else 64)
    data = []
    for i,row in zip(sel,raw,strict=True):
        expired()
        r,a,d,b = q[i],t[i],route[i],obs[i]
        c = r["category"]
        assert row["category"]==a["category"]==b["category"]==c
        assert row["ticket"]==r["ticket"] and row["digest"]==r["sha256"]==a["digest"]
        assert row["features"]==d["features"] and row["pixels"]==d["pixels"]
        assert list(row["arms"])==list(ARMS)
        lay = h["layouts"][c]
        assert lay["choices"]==[[319,350]]*4
        for k,p,n in zip(KEYS,lay["options"],lay["length"],strict=True):
            assert prompts[c][k] in p["text"] and len(p["ids"])==n+1 and p["ids"].count(-200)==1
        states = {}
        for arm,x in row["arms"].items():
            j = ALL.index(arm.removeprefix("pre_"))
            assert list(x["answers"])==list(KEYS) and x["slots"]==(576 if arm=="full" else 144)
            for f,form in enumerate(FORMS):
                zs = [x["answers"][form+str(w)] for w in range(2)]
                for z in zs:
                    assert 0<len(z["tokens"])<=LIMIT and ((z["tokens"][-1]==2)==(z["stop"]=="eos"))
                    assert len(z["scores"])==2 and z["peak"]>=max(z["scores"]) and np.isfinite(z["scores"]).all()
                    if z["raw"].strip() in ("A","B"):
                        assert z["tokens"][0]==lay["choices"][0][int(z["raw"].strip()=="B")]
                states[arm,form] = dict(pred=[prediction(z,w) for w,z in enumerate(zs)],
                  strict=[prediction(z,w,True) for w,z in enumerate(zs)],
                  score=[margin(z,w) for w,z in enumerate(zs)],caps=sum(z["stop"]=="cap" for z in zs),
                  length=lay["length"][2*f]+x["slots"],generated=sum(len(z["tokens"]) for z in zs),
                  proxy=b["score"][j,2*f],mass=b["area"]@(b["maps"][j]==2),visual=b["error"][j])
        data.append((a,states))
    native = [x for x in checks if x["arm"]=="full"]
    return phase,data,dict(images=len(raw),nchecks=len(checks),top=sum(x["top"] for x in checks),
              diff=max(x["diff"] for x in checks),native=len(native),replayed=sum(x["same"] for x in native),
              uniform_diff=max(r["uniform_diff"] for r in raw))


def relative(values):
    return values-values.mean(axis=1,keepdims=True)


def association(a,b):
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    x,y = relative(a),relative(b)
    d = np.linalg.norm(x)*np.linalg.norm(y)
    return (x*y).sum()/d if d>0 else ""


def evaluate(phase,data):
    ans,opposed,moves,linkage,between = [],[],[],[],[]
    for cat in ("all",*CHAPTERS):
        expired()
        rows = [(u,q) for u,q in data if cat in ("all",u["category"])]
        y = np.array([u["kind"] for u,q in rows])
        idx = np.array([(i,j) for i,(a,_) in enumerate(rows) for j,(b,_) in enumerate(rows)
                     if a["category"]==b["category"] and a["kind"]==0 and b["kind"]==1])
        assert len(idx)==len(rows)*(1 if phase=="pilot" else 2)
        agg = {}
        for form in FORMS:
            base = dict(phase=phase,category=cat,form=form)
            ref = {}
            for arm in ARMS:
                q = [v[arm,form] for _,v in rows]
                s,r,p = compare(q,y,idx)
                agg[arm,form] = s
                lens = [v["length"] for v in q]
                ans.append(dict(**base,arm=arm,**r,prefill_min=min(lens),prefill_max=max(lens),generated=sum(v["generated"] for v in q)))
                opposed.append(dict(**base,arm=arm,**p))
                z = s["z"]
                c = np.array([v["proxy"] for v in q])
                m = np.array([v["mass"] for v in q])
                l = np.array([v["visual"] for v in q])
                if arm=="full":
                    z0,c0 = z,c
                delta = abs(z-z0).mean(1)
                rated = s["correct"].sum(1)
                signed = z.mean(1)*(1-2*y)
                diff = abs(c-c0)
                ref[arm] = dict(drift=diff,mass=m,l2=l,gap=c*(1-2*y),answer_change=delta,hits=rated,response=signed)
                rest = agg["full",form]
                same = s["p"]==rest["p"]
                linkage.append(dict(**base,arm=arm,n=len(q),mass=m.mean(),mae=diff.mean(),mae_lm=delta.mean(),
                          l2=l.mean(),same_clip=(c*c0>0).sum(),same_both=same.all(1).sum(),
                          same_any=same.sum(),changed_when_proxy_fixed=((c*c0>0)&(~same.all(1))).sum(),
                          proxy_hit=(c*(1-2*y)>0).sum(),
                          same_order=(s["direct"]==rest["direct"]).sum()))
            # Compare alternative budgets within each image. A single layout supplies both option orders.
            for name,options in (("post",POST[1:]),("pre",tuple("pre_"+k for k in PRE))):
                xy = {k:np.stack([ref[a][k] for a in options],axis=1) for k in ref[options[0]]}
                for u,v in (("drift","answer_change"),("l2","answer_change"),("mass","response"),
                            ("mass","hits"),("gap","response"),("gap","hits")):
                    between.append(dict(**base,stage=name,layout_count=len(options),n=len(rows),proxy=u,outcome=v,
                           correlation=association(xy[u],xy[v])))
        for a,f in product(ARMS,FORMS):
            options = [("full",f),("uniform",f),("semantic",f),(a,"label")]
            if a.startswith("pre_"):
                options.extend([("pre_uniform",f),(a[4:],f)])
            for b,t in dict.fromkeys(options):
                if (a,f)==(b,t) or cat!="all":
                    continue
                moves.append(dict(phase=phase,arm=a+"."+f,vs=b+"."+t,n=len(rows),pairs=len(idx),
                       **transitions(agg[a,f],agg[b,t])))
    return ans,opposed,moves,linkage,between


def main():
    ids = parents()
    phase,data,audit = collect(ids)
    parts = evaluate(phase,data)
    for name,rows in zip(("answers","opposed","moves","linkage","association"),parts,strict=True):
        table(name+".csv",rows)
    dump_metrics([metric("LLaVA manual "+phase,"mmad",r["arm"]+"."+r["form"],"correct both orders",
                   r["both"],"count","answers.csv") for r in parts[0] if r["category"]=="all"])
    save("summary.json",dict(inputs=ids,phase=phase,**audit))


if __name__=="__main__":
    main()

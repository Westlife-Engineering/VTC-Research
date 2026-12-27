"""T02 scoring. Join every warm-up and timed request to its full development arm by object ID."""
from collections import defaultdict
import numpy as np
from common import PRODUCTS, metrics, paired, parent_file, product_rows, read_jsonl, save
from scorecard import dump_metrics, metric, parents, read, roc_weights, table


def quality(product,c,e,scale):
    p=product
    split=product_rows(p)
    rows=split["fit"]+split["dev"]
    ids=[r["id"] for r in rows]
    n=len(split["fit"])
    y=np.array([r["label"] for r in split["dev"]],bool)
    tiny=np.array([r["tiny"] for r in split["dev"]],bool)
    s={}
    for side in [392,672]:
        grid=read(e,f"scores-{p}-{side}.json")
        assert grid["ids"]==ids
        for op,key in [("full","lm"),("b16","b16p.near.top2"),("b24","b24p.near.top2")]:
            s[f"{op}@{side}"]=np.array(grid["scores"][key])
    layout=read(c,f"scores-{p}-b16.json")
    assert set(ids)==set(layout["ids"]) and len(ids)==len(layout["ids"])
    ix=[layout["ids"].index(i) for i in ids]
    ls={k:np.asarray(v)[ix] for k,v in layout["scores"].items()}
    assert np.array_equal(s["full@672"],ls["full"])
    for op,key in [("u72","uniform72"),("u192","uniform192"),("m192","mean192"),("gate","gate_uniform")]:
        s[op+"@672"]=ls[key]
    scaled=read_jsonl(parent_file(scale,"predictions.jsonl"))
    paired(scaled,rows)
    for key in scaled[0]["score"]:
        s[key]=np.array([r["score"][key]["score"] for r in scaled])
    entries={}
    for i,r in enumerate(rows):
        if i<n:
            continue
        entries[r["id"]]=dict(product=p,scores={k:v[i] for k,v in s.items()},
                              gate_k=int(ls["gate_k"][i]),risk=float(ls["peak72"][i]))
    return dict(lookup=entries,rows=rows,n=n,y=y,tiny=tiny,s=s)


def report(p,q,arms,ids,split):
    take=np.array([r["id"] in ids for r in q["rows"][q["n"]:]])
    y,m=q["y"][take],q["tiny"][take]
    def eval_arm(arm,base=None):
        v=q["s"][arm]
        z=v[q["n"]:][take]
        x,b=metrics(z,y,m,v[:q["n"]],base)
        w=roc_weights(z,~y)
        x.update(roc05_all=w[y].mean(),roc05_tiny=w[m].mean() if m.any() else None)
        return x,b
    anchors=["full@672","full@392"]
    if "full@588" in arms:
        anchors+=["full@588"]
    if "u72@672" in arms:
        anchors+=["u72@672"]
    rows=[]
    for a in anchors:
        _,alert=eval_arm(a)
        for arm in arms:
            d,_=eval_arm(arm,alert)
            rows.append(dict(split=split,product=p,arm=arm,vs=a,**d))
    return rows


def main():
    t1,t2,c,e,*extra=parents()
    scales={read(r)["config"]["product"]:r for r in extra}
    assert set(scales)==set(PRODUCTS) and len(scales)==len(extra)
    q={p:quality(p,c,e,scales[p]) for p in PRODUCTS}
    lookup={i:r for v in q.values() for i,r in v["lookup"].items()}
    assert len(lookup)==86
    used=set()
    per_object=[]
    total=[]
    source=[]
    uuids=set()
    checks=0
    for split,t in [("T01",t1),("T02",t2)]:
        info=read(t)
        plan=read(t,"plan.json")
        cfg=read(t,"config.json")
        uuids.add(cfg["hardware"]["uuid"])
        obs=read(t,"occupancy.json")["samples"]
        assert obs and all(not r["foreign"] and r["state"].split(",")[0]==cfg["hardware"]["uuid"] for r in obs)
        ids=plan["query_ids"]
        assert len(ids)==len(set(ids))==info["objects"] and not used.intersection(ids)
        used.update(ids)
        prof=read_jsonl(parent_file(t,"latency.jsonl"))
        arms=plan["arms"]
        assert set(arms)==set(info["arms"])
        assert plan["batch"]==1 and plan["warmup"]==10 and info["exclusive"]
        expected=[(phase,arm,i) for phase in ["warmup","forward","reverse"]
                  for arm in (arms[::-1] if phase=="reverse" else arms)
                  for i in (ids[:10] if phase=="warmup" else (ids[::-1] if phase=="reverse" else ids))]
        assert expected==[(r["phase"],r["arm"],r["id"]) for r in prof]
        times=defaultdict(list)
        for r in prof:
            entry=lookup[r["id"]]
            assert r["product"]==entry["product"] and r["score"]==entry["scores"][r["arm"]]
            op,side=r["arm"].split("@")
            n=(int(side)//28)**2
            if op=="gate":
                assert r["k"]==entry["gate_k"] and r["risk"]==entry["risk"] and r["high"]==(r["k"]==192)
                assert r["high"]==(r["risk"]>plan["cuts"][r["product"]])
            else:
                assert r["k"]==(n if op=="full" else 0 if op.startswith("b") else int(op[1:]))
            assert r["side"]==int(side) and r["n"]==n and r["ratio"]==r["k"]/n
            if r["k"]:
                assert r["length"]==r["k"]+37
            if r["phase"]!="warmup":
                times[r["arm"]].append(r)
            checks+=1
        for arm,records in times.items():
            ss=info["arms"][arm]
            x=np.array([r["ms"] for r in records])
            assert len(x)==2*len(ids) and ss["mean_ms"]==x.mean() and ss["p95_ms"]==np.percentile(x,95)
            total.append(dict(split=split,arm=arm,objects=len(ids),calls=len(x),N=records[0]["n"],
                              **{k:v for k,v in ss.items() if k not in ["n","pass_mean_ms"]},
                              forward_ms=ss["pass_mean_ms"][0],reverse_ms=ss["pass_mean_ms"][1],
                              occupancy_checks=len(obs),run=t))
            if split=="T02":
                for key in ("mean_ms","p95_ms"):
                    source.append(metric("RGB-to-score","P0-T02",arm,key,ss[key],"ms","cost.csv"))
        for p in PRODUCTS:
            per_object.extend(report(p,q[p],arms,set(ids),split))
    assert len(uuids)==1 and len(used)==60
    for p in PRODUCTS:
        per_object.extend(report(p,q[p],list(q[p]["s"]),set(lookup),"dev"))
    table("cost.csv",total)
    table("product.csv",per_object)
    sums=[]
    for group in ("dev","T01","T02"):
        for arm in sorted({r["arm"] for r in per_object if r["split"]==group}):
            for base in ("full@672","full@392","full@588","u72@672"):
                z=[r for r in per_object if (r["split"],r["arm"],r["vs"])==(group,arm,base)]
                if not z:
                    continue
                assert len(z)==2
                fields=("n_pos","n_neg","n_tiny","tp","micro","fp","ties","cal_ties","pos_up","pos_down",
                        "neg_up","neg_down","micro_up","micro_down")
                m=dict(split=group,arm=arm,vs=base,**{k:sum(r[k] for r in z) for k in fields},
                       **{"macro_"+k:np.mean([r[k] for r in z]) for k in ("auc","roc05_all","roc05_tiny")})
                sums.append(m)
                if base=="full@672" and group=="dev":
                    source.append(metric("AD","P0-dev",arm,"macro_AUROC",m["macro_auc"],"fraction","quality.csv"))
                    print(arm,round(m["macro_auc"],3),m["micro"],m["fp"])
    table("quality.csv",sums)
    dump_metrics(source)
    save("summary.json",dict(disjoint_queries=len(used),verified_requests=checks,verified_scores=checks,
                             rounds=len(total),quality=86,uuid=uuids.pop(),calibration="per arm 16 fit normals",
                             scope="development; measured latency excludes bank build and initial decoding"))


if __name__=="__main__":
    main()

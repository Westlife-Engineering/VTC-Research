"""NI01. Reload both MMAD images and compare fixed-location changes within LLaVA."""
from collections import defaultdict
import numpy as np
from PIL import Image
from common import expired,parent_file,read_jsonl,save,sha
from crossdensity.compare import measure
from crossdensity.layout import ARMS,BASE,SEED,TASKS,cells,jobs,pieces,plan
from multitask.grade import bootstrap
from multitask.panel import rgb
from multitask.release import BOX,load
from scorecard import dump_metrics,metric,parents,read,table


def collect():
    frozen,assets,mv,geometry,layout,tests,pilot,rest=parents()[:8]
    assert read(tests)["tests"] in (5,7)
    assert read(geometry)["locked"]==sha(parent_file(geometry,"locked.jsonl").read_bytes())
    core={z["uid"]:z["summary"]["core"] for z in read_jsonl(parent_file(geometry,"locked.jsonl"))}
    assert len(core)==40 and sum(core.values())==19
    ref=read(mv)
    tokens=ref["tokens"]
    assert ref["inputs"][0]==assets
    registry={}
    for part,rid in (("pilot",pilot),("rest",rest)):
        cfg=read(rid)
        assert cfg["inputs"][:5]==parents()[:5] and cfg["seed"]==SEED and cfg["part"]==part
        assert cfg["model"]=="LLaVA7" and list(ARMS)==cfg["arms"]
        assert all(cfg[k]==ref[k] for k in ("tokens","freeze","map","side","prompt"))
        arr=read_jsonl(parent_file(rid,"density.jsonl"))
        assert len(arr)==cfg["n"]==(16 if part=="pilot" else 76)
        for row in arr:
            assert row["uid"] not in registry
            registry[row["uid"]]=(row,part)
    boxes=load("mmad_bbox.json",BOX)
    layouts=read_jsonl(parent_file(layout,"layout.jsonl"))
    inputs=[]
    tests=defaultdict(list)
    sensitivity=defaultdict(list)
    checked=set()
    for (d,rs),z in zip(jobs(frozen),layouts,strict=True):
        expired()
        uid=d["uid"]
        raw,part=registry.pop(uid)
        assert (part=="pilot")==d["pilot"] and z["uid"]==uid
        assert len(raw["templates"])==len(set(raw["templates"]))==2
        p=plan([boxes[r["id"]] for r in rs],uid)
        assert p==z["layout"]
        anchors={"full":list(range(576)),"mean":[cells([i])[0] for i in range(144)]}
        for region in ("hot","cold"):
            anchors[region+".detail"]=anchors[region+".repeat"]=[s[0] for s,k in pieces(p,region)]
        first=(part,d["task"]) not in checked
        for row,case in zip(rs,raw["cases"],strict=True):
            assert case["image"]==row["sha256"]
            assert case["rgb"]==sha(rgb(row).resize((392,392),Image.Resampling.BICUBIC).tobytes())
            arm=case["arms"]
            assert set(arm)==set(ARMS)
            for a,v in arm.items():
                b=a.removeprefix("tight_")
                assert v["ix"]==anchors[b] and len(v["scores"])==len(v["top"])==2
                assert v["content"]==arm[b]["content"]
                if a!=b:
                    assert v["pos"]!=arm[b]["pos"] and v["pos"]==arm["tight_mean"]["pos"]
            for region in ("hot","cold"):
                u,v=[arm[region+k] for k in (".detail",".repeat")]
                assert u["pos"]==v["pos"] and u["content"]!=v["content"]
            assert arm["hot.detail"]["pos"]!=arm["cold.detail"]["pos"]
            assert set(case["audits"])==(set(ARMS) if first else set())
            for k,t in case["audits"].items():
                for i,r in enumerate(t):
                    assert np.abs(np.subtract(arm[k]["scores"][i],r["scores"])).max()==r["pair"]
                    assert r["top"]==int(arm[k]["top"][i]==r["token"])
                    tests[k].append(r)
        checked.add((part,d["task"]))
        arm={a:measure(d["views"],[r["arms"][a] for r in raw["cases"]],tokens) for a in ARMS}
        if first:
            for a in ARMS:
                rows=[]
                for r in raw["cases"]:
                    u=r["audits"][a]
                    rows.append(dict(scores=[t["scores"] for t in u],top=[t["token"] for t in u],mass=[0.,0.]))
                b1=measure(d["views"],rows,tokens)
                sensitivity[a].append((arm[a],b1))
        inputs.append((d,p,core.get(uid,False),arm))
    assert len(inputs)==92 and len(checked)==7 and not registry
    audits=[]
    for k,t in tests.items():
        assert len(t)==28
        diffs=sensitivity[k]
        assert len(diffs)==7
        audits.append(dict(arm=k,n=len(t),native=int(k=="full")*len(t),top=sum(u["top"] for u in t),
                           max_vocab=max(u["max"] for u in t),max_letters=max(u["pair"] for u in t),
                           exact=sum(u["max"]==0 for u in t),
                           max_evidence=max(abs(v["evidence"]-w["evidence"]) for v,w in diffs),
                           order_flips=sum((v[m]>0)!=(w[m]>0) for v,w in diffs for m in ("first_order","swap_order")),
                           sign_flips=sum(v["positive"]!=w["positive"] for v,w in diffs)))
    return inputs,audits


def effects():
    for pre in ("","tight_"):
        mean,hd,hr,cd,cr=[pre+k for k in BASE]
        for name,plus,minus in (("near_detail",[hd],[hr]),("far_detail",[cd],[cr]),
            ("interaction",[hd,cr],[hr,cd]),("repeat_site",[hr],[cr]),("detail_site",[hd],[cd]),
            ("near_mean",[hd],[mean]),("copy_mean",[hr],[mean]),("near_full",[hd],["full"]),
            ("mean_full",[mean],["full"])):
            yield pre+name,plus,minus
    for name in BASE:
        yield "numbering."+name,["tight_"+name],[name]
    for region in ("hot","cold"):
        d,r=region+".detail",region+".repeat"
        yield "numbering.delta."+region,["tight_"+d,r],["tight_"+r,d]
    _,d,r,u,v=BASE
    yield "numbering.interaction",["tight_"+d,"tight_"+v,r,u],["tight_"+r,"tight_"+u,d,v]


def main():
    inputs,audits=collect()
    sums=[]
    paired=[]
    metrics=[]
    avg=("evidence","bias","abs_d","mass","first_order","swap_order")
    for group in ("all","core","otherloc","clean","pilot","rest",*TASKS):
        sub=[(d,x) for d,p,c,x in inputs if group in ("all",d["task"],
              "core" if c else "otherloc" if d["task"]=="loc" else "",
              "clean" if p["clean"] else "","pilot" if d["pilot"] else "rest")]
        n=len(sub)
        ix=bootstrap([d["task"] if n<=24 else d["task"]+"/"+d["source"] for d,_ in sub])
        meta=dict(group=group,n=n)
        for arm in ARMS:
            data=[x[arm] for _,x in sub]
            val={k:(np.mean if k in avg else np.sum)([v[k] for v in data]) for k in data[0]}
            sums.append(dict(**meta,arm=arm,**val))
            if group=="all":
                metrics.append(metric("mmad.NI01","mmad","LLaVA7."+arm,"response",val["evidence"],
                                      "logit","means.csv"))
        for name,plus,minus in effects():
            for k in ("evidence","sepboth","robust","hits","four","strict","first_order","swap_order"):
                f=np.mean if k in avg else np.sum
                a=np.array([sum(x[u][k] for u in plus)-sum(x[u][k] for u in minus) for d,x in sub])
                lo,hi=np.percentile(f(a[ix],1),[2.5,97.5])
                paired.append(dict(**meta,contrast=name,measure=k,delta=f(a),lo=lo,hi=hi,
                                   up=(a>0).sum(),down=(a<0).sum()))
    table("all_effects.csv",paired)
    table("effects.csv",[r for r in paired if r["measure"]=="evidence" or (
          r["measure"] in ("sepboth","hits","four") and r["contrast"].removeprefix("tight_")
          in ("interaction","near_detail","far_detail","repeat_site","near_mean"))])
    table("means.csv",sums)
    table("checks.csv",audits)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),model="LLaVA7",n=len(inputs),seed=2481,bootstrap=4096))


if __name__=="__main__":
    main()

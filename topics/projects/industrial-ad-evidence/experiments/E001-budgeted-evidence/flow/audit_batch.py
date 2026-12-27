"""DINO22. Check all timings, per-read positions and decisions against D12b."""
from collections import defaultdict
import numpy as np
from common import parent_file, read_jsonl, save, PRODUCTS, product_rows
from flow.simulate import P
from scorecard import parents, read, table


def timing(group):
    out = dict(n=len(group))
    for key in ("first_ms","second_ms","b1_ms","b2_ms","b1_cpu","b2_cpu","b1_mib","b2_mib"):
        a = np.array([e[key] for e in group])
        out[key] = a.mean()
        out[key+"_p95"] = np.percentile(a,95)
        out[key+"_max"] = a.max()
    out["calls"] = np.mean([e["calls"]/2 for e in group])
    out["save_fraction"] = 1-out["b2_ms"]/out["b1_ms"]
    out["first_delta"] = out["b2_ms"]-out["first_ms"]
    out["tail_delta"] = out["b2_ms"]-out["b1_ms"]
    return out


def analyze(source):
    cfg = read(source)
    t12,name = cfg["source"],cfg["arm"]
    original = read_jsonl(parent_file(t12,"latency.jsonl"))
    base = {r["id"]:r for r in original if r["phase"]=="forward" and r["arm"]==name}
    assert len(base)==506
    traces = read_jsonl(parent_file(source,"latency.jsonl"))
    obs = read(source,"occupancy.json")["samples"]
    assert obs and not any(r.get("error") or r["foreign"] for r in obs)
    uuids = {r["state"].split(",")[0] for r in obs}
    assert len(uuids)==1
    keys = {p:read(source,p+".json") for p in P}
    labels = {r["id"]:r["label"] for p in P for r in product_rows(p,
                "manifest" if p in PRODUCTS else "extension",roles=("dev",))["dev"]}
    assert len(labels)==len(base)
    for p,v in keys.items():
        assert v["delta_cut"]==v["delta_fit"]==0 and v["ids"]==read(t12,p+".json")["ids"]
    assert len(traces)==cfg["count"]+len(P)*10==3472
    issues = defaultdict(list)
    rings = defaultdict(list)
    records = defaultdict(list)
    detail = []
    for e in traces:
        p,phase,case = e["product"],e["phase"],e["case"]
        assert e["ids"]==[keys[p]["ids"][e[k]] for k in ("i","next")]
        assert e["b1_ms"]==sum(z["ms"] for z in e["b1_stats"])>0
        assert e["b2_ms"]==e["b2_stats"]["ms"]>0
        assert e["calls"]==sum(base[i]["called"] for i in e["ids"])
        for j,i in enumerate(e["ids"]):
            prior = base[i]
            threshold = prior["threshold"]
            assert threshold==keys[p]["cut"]
            for method in ("b1","b2"):
                flag,seq = e[method][j]
                x = seq[0][0]
                assert (x-1.5<=threshold<x+1.5)==(len(seq)==2)
                score = x if len(seq)==1 else np.clip((x+seq[1][0])/2,x-1.5,x+1.5)
                assert flag==(score>threshold)
                if method=="b1":
                    assert [flag,seq]==[prior["alert"],prior["obs"]]
                else:
                    err = dict(gate=int(len(seq)!=len(prior["obs"])),alert=int(flag!=prior["alert"]))
                    for key in ("raw","z","peaks","work"):
                        err[key] = 0
                    for u,v in zip(seq,prior["obs"]):
                        err["raw"] = max(err["raw"],abs(u[1][0]-v[1][0]))
                        err["z"] = max(err["z"],abs(u[0]-v[0]))
                        err["peaks"] |= int(u[2]!=v[2])
                        err["work"] |= int(u[3:]!=v[3:])
                    assert err==e["check"][1][j]
                    if phase!="warm":
                        issues[i].append(err)
                        if err["alert"] or err["gate"] or err["peaks"]:
                            detail.append(dict(product=p,case=case,phase=phase,j=e["j"],i=i,
                                     threshold=threshold,head=prior["obs"][0][0],new_head=x,
                                     old_alert=prior["alert"],new_alert=flag,**err))
        if phase=="warm":
            continue
        rings[p,case,phase].append(e)
        for who in ("all",p):
            for calls in ("all",str(e["calls"])):
                records[who,case,calls,"all"].append(e)
        for key in (phase,("B2" if e["two_first"] else "B1")+"first"):
            records["all",case,"all",key].append(e)
    for (p,case,phase),seq in rings.items():
        idx = [e["ids"][0] for e in seq]
        assert [e["j"] for e in seq]==list(range(len(seq)))
        assert [e["ids"][1] for e in seq]==idx[1:]+idx[:1]
        if phase=="reverse":
            assert idx==[e["ids"][0] for e in reversed(rings[p,case,"forward"])]
        if case=="dev":
            assert sorted(idx)==sorted(keys[p]["ids"])
        else:
            assert len(seq)==100 and sum(labels[i] for i in idx)==int(case)
    assert len(rings)==36 and set(issues)==set(base)
    counts = []
    for p in ("all",*P):
        members = list(issues) if p=="all" else keys[p]["ids"]
        stats = {k:[max(x[k] for x in issues[i]) for i in members] for k in issues[members[0]][0]}
        counts.append(dict(product=p,n=len(members),changed=sum(v>0 for v in stats["raw"]),
                     **{k:(max if k in ("raw","z") else sum)(vals) for k,vals in stats.items()}))
    table("drift.csv",counts)
    if detail:
        table("cases.csv",detail)
    costs = [dict(product=p,case=case,group=group,order=order,**timing(z))
             for (p,case,group,order),z in records.items()]
    table("cost.csv",costs)
    return dict(source=source,original=t12,uuid=next(iter(uuids)),checks=counts[0],
                pairs=cfg["count"],samples=len(obs),validated=len(traces),exact=not any(
                counts[0][k] for k in ("changed","gate","peaks","alert","work","z")))


if __name__=="__main__":
    save("summary.json",analyze(parents()[0]))

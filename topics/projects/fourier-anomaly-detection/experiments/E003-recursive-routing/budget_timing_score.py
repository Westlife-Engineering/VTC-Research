"""STA07. Direct quality at the observed budget and same-clock paired timing."""
from __future__ import annotations

from collections import Counter
import csv
import math
from pathlib import Path
import re
import sys

import numpy as np

from designs import AP, FULL, M, OUTPUTS, P
import paired as p
from timing_path_budget import ARMS, expected_k
from timing_schedule import SIZES, edge


ANCHOR, PARENT = "r94_11", "r69_mad"
RANDOM, LOCAL = "ag_random_16", "r35_j_local"
ORIGINAL = [FULL, P, M, AP, "A192", "uniform", "ag"]
CORE = [*ARMS, ANCHOR, PARENT, *ORIGINAL]
RESIZE = {"resize616":"V00", "resize532":"V02"}
SOURCES = {**dict.fromkeys(ARMS,"R123"), ANCHOR:"R94", PARENT:"R69",
           **dict.fromkeys(ORIGINAL,"R01"), RANDOM:"R03", LOCAL:"R40", **RESIZE}
CHECKS = {"S109": [*ARMS,PARENT,*ORIGINAL], "STA05": [ANCHOR,PARENT,*ORIGINAL],
          "S13":[RANDOM], "STA03":[LOCAL], "SV00":["resize616"], "SV02":["resize532"]}
SETS = ("MVTec","VisA")
POOLS = (*SETS,"mixed")
CODE = ["paired.py","test_paired.py","STATS.md","designs.py","tables.py",
        "timing_path_budget.py","overlap_verify.py","timing_schedule.py",
        "test_budget_timing_score.py","BUDGET_TIMING_SCORE.md"]


def design(arms,pairs):
    arms = list(arms)
    assert set(CORE)<=set(arms)<=set(SOURCES)
    budgets = {}
    for a in arms:
        ks = sorted({expected_k(a,b,0 if a in SIZES else 192) for b in "LH"})
        budgets[a] = ks[0] if len(ks)==1 else ks
    d = dict(arms=arms,pairs=[list(pair) for pair in pairs],factorials={},
             budgets=budgets,timed_arms=arms.copy())
    p.design(d)
    return d


def config(name,clock,quality,arms,pairs):
    d = design(arms,pairs)
    assert re.fullmatch(r"TA07[A-Za-z0-9_-]*",clock)
    assert set(quality)==set(d["arms"])
    assert len({quality[a] for a in ARMS})==1
    for a,tag in quality.items():
        if a=="resize532" or a in ARMS:
            assert re.fullmatch(SOURCES[a]+r"[A-Za-z0-9_-]*",tag)
        else:
            assert tag==SOURCES[a],(a,tag)
    pred = list(dict.fromkeys(quality[a] for a in d["arms"]))
    checks = [tag for tag,witnesses in CHECKS.items() if set(witnesses)&set(quality)]
    assert len(set([*pred,clock,*checks]))==len(pred)+len(checks)+1
    return dict(name=name,kind="score-only",program="budget_timing_score.py",
                decision="records/TA06.md",design="configs/"+name+"_design.json",
                parents=[*pred,clock,*checks],pred=pred,timing=[clock],checks=checks,
                quality=dict(quality),arms=d["arms"],pairs=d["pairs"],
                samples=["A","calibration","latency_A"],reserve_bytes=3_000_000_000,
                code=CODE.copy(),outputs=[*OUTPUTS,"cost.csv"])


def _hash(v):
    assert isinstance(v,str) and re.fullmatch("[0-9a-f]{64}",v)


def verify(s,r):
    """Parse one signed quality reading. A zero selection budget denotes the whole grid."""
    a,b = r["arm"],r["branch"]
    assert a in SOURCES and isinstance(b,str) and b
    assert all(r[k]==s[k] for k in ("id","sha256","role"))
    assert all(k not in r or r[k]==s[k] for k in ("label","tiny","group_id","dataset","product"))
    z = edge(a)//28
    assert r["n"]==z*z and r["grid"]==[z,z] and r["text_rows"]==37
    k = expected_k(a,b,0 if a in SIZES else 192)
    assert type(r["k"]) is int and r["k"]==(k or z*z)
    order,sel = r["order"],r["selected"]
    for ii in (order,sel):
        assert type(ii) is list and len(ii)==k and all(type(i) is int and 0<=i<z*z for i in ii)
    assert len(set(order))==k and sel==sorted(order)
    for key in ("visual_hash","position_hash_full","position_hash","ids_hash","mask_hash"):
        _hash(r[key])
    assert (r["position_hash"]==r["position_hash_full"])==(k==0)
    assert all(type(r[v]) in (int,float) and math.isfinite(r[v]) for v in ("score","yes","no"))
    assert r["score"]==r["yes"]-r["no"] and max(r["yes"],r["no"])<=0.
    if a in ARMS or a in (ANCHOR,PARENT):
        sig = r["signals"]
        assert all(math.isfinite(sig[v]) for v in ("pool","cut"))
        assert b==("L" if sig["pool"]<sig["cut"] else "H")
        assert r["action"]==("X_RO_2_FO" if b=="L" else "X_OO_8_FO")
        assert r["tracks"]=={r["action"]:k} and r["steps"]==k
    if a in ARMS:
        assert r["readout_arm"]==a
        _hash(r["active_sha"])
    if a in RESIZE:
        assert r["action"]==r["readout_arm"]==a and b=="single"
    if a==RANDOM:
        _reduced(s,r,False)
    h,t = r["hit"],r["defect"]
    if s["label"] and a not in RESIZE:
        ids,areas = s["target"]
        kept = set(sel) if k else set(range(576))
        assert type(h) is type(t) is int and t==len(ids)==len(set(ids))>0
        assert h==len(kept.intersection(ids)) and all(0<=i<576 for i in ids)
        assert r["coverage"]==sum(v for i,v in zip(ids,areas,strict=True) if i in kept)/sum(areas)
    else:
        assert h is t is r["coverage"] is None
    if s["role"]=="calibration":
        return r["score"]
    return r["score"],b,h,t,sum(1<<i for i in sel) if k else None


def _reduced(s,r,timed):
    # The full bank of toothbrush already fits under the 16-reference cap.
    n = 12 if p.product(s)==("MVTec","toothbrush") else 16
    size = n*576*3584*2
    assert r["reduced"] is True and r["risk_n"]==r["search_n"]==n
    assert r["risk_reduced"] is (n==16) and r["search_reduced"] is (n==16)
    assert r["action"]=="ag" and r["branch"]=="single" and 0<=r["r"]==r["original_r"]<=1
    assert r["resident_bytes"]==size+n*4
    _hash(r["bank_signature"])
    if timed:
        assert r["search_reused"] is False and not r.get("route_reused") and r["bank_bytes"]==size


def match_clock(s,row,both):
    common = ("arm","id","role","sha256","grid","n","text_rows","k","selected","position_hash",
              "position_hash_full","ids_hash","mask_hash","visual_hash","yes","no","score",
              "branch","action","steps","x")
    optional = ("signals","tracks","r","original_r","search_n","risk_n","bank_signature")
    for j in (0,1):
        timed = both[j,row["arm"]]
        assert timed["pass_id"]==j
        for k in (*common,*optional):
            if k in common or k in row or k in timed:
                assert timed[k]==row[k],(row["id"],row["arm"],j,k)
        if row["arm"]==RANDOM:
            _reduced(s,timed,True)


def load(state,samples,data):
    import study as st
    cfg = state["config"]
    pred = {a:{} for a in cfg["arms"]}
    sizes = {a:{} for a in pred}
    ignored,gates,prompts = Counter(),{},{}
    for tag in cfg["pred"]:
        root,job,status,paths = st.info(tag)
        assert root.name==state["parents"][cfg["parents"].index(tag)]
        assert status["receipt"]==state["receipts"][tag]
        assert all(job["samples"][s]==state["samples"][s] for s in ("A","calibration"))
        job = job["config"]
        allowed = {a for a in pred if cfg["quality"][a]==tag}
        assert allowed<=set(job["arms"]) and job["samples"]==["A","calibration"]
        if allowed&set(ARMS):
            assert job["stage"]=="budget_rgb" and job["level"]=="complete" and job["round"]=="R123"
            assert job["arms"]==ARMS and not job["audit"] and not job.get("cache_run")
        if allowed&set(RESIZE):
            assert job["stage"]=="resize" and job["arms"]==list(allowed) and not job["audit"]
        assert paths and all(Path(f).name=="predictions.jsonl" for f in paths)
        for path in paths:
            st.check_stop()
            for row in p.records([path]):
                sid,a = row["id"],row["arm"]
                assert sid in samples and a in job["arms"]
                if a not in allowed:
                    assert a not in pred
                    ignored[a]+=1
                    continue
                assert sid not in pred[a]
                s = samples[sid]
                pred[a][sid] = verify(s,row)
                sizes[a][sid] = row["k"]
                if sid in data:
                    match_clock(s,row,data[sid])
                if a in ARMS or a in (PARENT,ANCHOR):
                    assert gates.setdefault(sid,row["branch"])==row["branch"]
                if a not in RESIZE:
                    sig = tuple(row[k] for k in ("visual_hash","position_hash_full","ids_hash","mask_hash"))
                    assert prompts.setdefault(sid,sig)==sig
    assert all(v.keys()==samples.keys() for v in pred.values()) and gates.keys()==samples.keys()
    assert pred[PARENT]==pred[ANCHOR]
    return pred,sizes,gates,dict(ignored)


def _index(rows,keys):
    out = {tuple(r[k] for k in keys):r for r in rows}
    assert len(rows)==len(out)
    return out


def compare(tag,summary,details,prior,old):
    """Exact match on all shared estimands. Historical timings never enter the comparison."""
    assert prior["split"]=="A" and prior["seed"]==p.SEED and prior["resamples"]==p.REPS
    arms = set(summary["design"]["arms"])
    common = arms & set(prior["design"]["arms"])
    assert (set(CHECKS[tag]) & arms)<=common
    alias = {a:a for a in sorted(common)}
    if tag=="S109":
        alias[ANCHOR] = PARENT
    before = set(map(tuple,prior["design"]["pairs"]))
    overlap = {(a,b):(alias[a],alias[b]) for a,b in summary["design"]["pairs"]
               if a in alias and b in alias and (alias[a],alias[b]) in before}
    def same(batch,past,ds):
        x,y = (_index(v["quality"],["dataset","arm"]) for v in (batch,past))
        for d in ds:
            for a,b in alias.items():
                assert dict(x[d,a],arm=b)==y[d,b],(tag,d,a,"quality")
        keys = ["dataset","candidate","reference"]
        x,y = (_index(v["pairs"],keys) for v in (batch,past))
        for d in ds+(("equal",) if len(ds)==2 else ()):
            for (a,b),(c,e) in overlap.items():
                assert dict(x[d,a,b],candidate=c,reference=e)==y[d,c,e],(tag,d,a,b)
    same(summary,prior,SETS)
    u,v = (_index(z["products"],["dataset","product"]) for z in (details,old))
    assert u.keys()==v.keys()
    for k,now in u.items():
        then = v[k]
        same(now,then,(k[0],))
        for a,b in alias.items():
            assert now["thresholds"][a]==then["thresholds"][b],(tag,k,a,"cut")
    return dict(aliases=alias,products=len(u),pairs=[list(x) for x in sorted(overlap)])


def point_check(samples,pred,summary,details):
    """Recompute raw point decisions including ordered contrasts with no prior pair."""
    products = {p.product(v):v for v in details["products"]}
    cells = p.bucket(samples.values(),lambda s:(*p.product(s),s["role"]))
    cuts = {a:{} for a in pred}
    for (d,k),prior in products.items():
        for a in pred:
            cal = sorted(pred[a][s["id"]] for s in cells[d,k,"calibration"])
            t = cal[len(cal)-len(cal)//20-1]
            assert prior["thresholds"][a]["point"]==t
            cuts[a][d,k] = t
    qualities = _index(summary["quality"],["dataset","arm"])
    pairs = _index(summary["pairs"],["dataset","candidate","reference"])
    for d in SETS:
        rows = [s for s in samples.values() if s["role"]=="A" and s["dataset"]==d]
        y = np.array([s["label"] for s in rows],bool)
        masks = [np.array([s["tiny"] for s in rows],bool),y,~y]
        values,thresholds,alarms = {},{},{}
        for a in pred:
            values[a] = np.array([pred[a][s["id"]][0] for s in rows])
            thresholds[a] = np.array([cuts[a][p.product(s)] for s in rows])
            alarms[a] = values[a]>thresholds[a]
            q = qualities[d,a]
            for m,z in zip(p.LIMIT,masks,strict=True):
                assert q["numerator"][m]==int((z&alarms[a]).sum()) and q["denominator"][m]==int(z.sum())
        for a,b in summary["design"]["pairs"]:
            changed = alarms[a]!=alarms[b]
            fixed = values[a]>thresholds[b]
            row = pairs[d,a,b]
            for m,z in zip(p.LIMIT,masks,strict=True):
                n = int(z.sum())
                assert n>0
                rescued = int((z&changed&(alarms[a]==y)).sum())
                lost = int((z&changed&(alarms[b]==y)).sum())
                assert row["transitions"][m]==dict(n=n,rescued=rescued,lost=lost)
                for predicted,table in ((alarms[a],row),(fixed,row["fixed_threshold"])):
                    diff = 100*(int((z&predicted).sum())-int((z&alarms[b]).sum()))/n
                    assert abs(table[m]["point"]-diff)<1e-10


def clock_check(summary,clock,data):
    """TA07 summary has pooled medians. Rebuild all quantiles from both raw passes."""
    arms = summary["design"]["arms"]
    timed = _index(summary["timing"],["dataset","arm"])
    assert set(timed)=={(d,a) for d in POOLS for a in arms} and set(clock["timings"])==set(arms)
    assert clock["paired"]==clock["quality_matches"]==len(data)*len(arms)
    for a in arms:
        old,now = clock["timings"][a],timed["mixed",a]
        rows = [pair[j,a] for pair in data.values() for j in (0,1)]
        ms = [r["ms"] for r in rows]
        bank = [r["bank_bytes"] for r in rows]
        assert old["observed"]==now["observations"]==len(ms)==2*len(data)
        assert old["ms_min"]==min(ms) and old["ms_max"]==max(ms)
        assert old["transfer_min"]==min(bank)
        assert old["transfer_max"]==now["transfer_peak_bytes"]==max(bank)
        assert old["transfer_mean"]==now["transfer_mean_bytes"]==sum(bank)/len(bank)
        assert clock["resident"][a]==now["resident_bytes"]==rows[0]["all_products_bytes"]
        assert clock["peak"][a]==now["peak_bytes"]==max(r["peak_bytes"] for r in rows)
        assert abs(old["p50"]-now["p50"]["point"])<1e-10
    pairs = summary["design"]["pairs"]
    ratios = _index(summary["ratios"],["dataset","candidate","reference"])
    assert len(ratios)==len(POOLS)*len(pairs)
    for d in POOLS:
        for a,b in pairs:
            for q in ("p50","p95"):
                v = ratios[d,a,b][q]
                assert v["point"]==timed[d,a][q]["point"]/timed[d,b][q]["point"]
                assert v["valid"]==p.REPS


def costs(samples,sizes,gates,data,timing):
    """A timing observation is one image-pass. Input budgets are per image."""
    by_arm = _index(timing,["dataset","arm"])
    assert set(data)<=samples.keys()==gates.keys() and all(samples[i]["role"]=="A" for i in data)
    assert all(v in ("L","H") for v in gates.values())
    report = []
    for d in POOLS:
        for pool in ("A","calibration","latency_A"):
            members = [i for i,r in samples.items() if (d=="mixed" or r["dataset"]==d)
                       and (i in data if pool=="latency_A" else r["role"]==pool)]
            assert members
            for group in ("all","L","H"):
                ids = [i for i in members if group=="all" or gates[i]==group]
                groups = {samples[i]["group_id"] for i in ids}
                for a,ks in sizes.items():
                    hist = Counter(ks[i] for i in ids)
                    n = len(ids)
                    total = sum(k*v for k,v in hist.items())
                    rec = dict(dataset=d,pool=pool,arm=a,gate=group,n=n,groups=len(groups),
                               low=sum(gates[i]=="L" for i in ids),high=sum(gates[i]=="H" for i in ids),
                               rows_min=min(hist,default=None),rows_max=max(hist,default=None),
                               k72=hist[72],k84=hist[84],k180=hist[180],k192=hist[192],
                               k_avg=total/n if n else None,text_rows=37,
                               lm_rows_avg=(total+37*n)/n if n else None,
                               distribution="|".join(f"{k}x{hist[k]}" for k in sorted(hist)),
                               observations=0,p50_ms=None,p95_ms=None,reference=ANCHOR,
                               ref_p50_ms=None,ref_p95_ms=None,p50_ratio=None,p95_ratio=None,
                               paired_mean_ms=None,paired_median_ms=None,paired_faster=None)
                    if pool=="latency_A" and n:
                        x,z = (np.asarray([data[i][j,b]["ms"] for i in ids for j in (0,1)],float)
                               for b in (a,ANCHOR))
                        diff = x-z
                        rec.update(observations=2*n,paired_mean_ms=float(diff.mean()),
                                   paired_median_ms=float(np.median(diff)),paired_faster=int((diff<0).sum()))
                        for q in (50,95):
                            mid = float(np.percentile(x,q))
                            ref = float(np.percentile(z,q))
                            rec[f"p{q}_ms"] = mid
                            rec[f"ref_p{q}_ms"] = ref
                            rec[f"p{q}_ratio"] = mid/ref
                            if group=="all":
                                t = by_arm[d,a]
                                assert (n,len(groups),2*n)==(t["images"],t["groups"],t["observations"])
                                assert abs(mid-t[f"p{q}"]["point"])<1e-10
                    report.append(rec)
    return report


def cost_control(report,prior):
    """S109 used 'combined' for the union, and 'projected_avg' for LM input length."""
    old = _index(prior,["dataset","pool","arm"])
    checked = 0
    for r in report:
        a = r["arm"]
        if r["gate"]!="all" or a not in CORE:
            continue
        key = ("combined" if r["dataset"]=="mixed" else r["dataset"],r["pool"],
               PARENT if a==ANCHOR else a)
        ref = old[key]
        for field in ("n","low","rows_min","rows_max","k72","k192"):
            assert r[field]==int(ref[field]),(key,field)
        assert r["distribution"]==ref["distribution"]
        assert r["k_avg"]==float(ref["k_avg"]) and r["lm_rows_avg"]==float(ref["projected_avg"])
        checked += 1
    return checked


def clock_input(state):
    import study as st
    from control import get,sha
    cfg = state["config"]
    tag, = cfg["timing"]
    root,frozen,status,paths = st.info(tag)
    assert root.name==state["parents"][cfg["parents"].index(tag)]
    assert status["receipt"]==state["receipts"][tag]
    run = frozen["config"]
    assert run["stage"]=="latency" and run["pool"]=="latency_A" and run["cache"]=="pinned_host"
    assert run["arms"]==cfg["arms"] and run["quality"]==cfg["quality"]
    assert run["passes"]==2 and run["max_workers"]==1 and run["warmup"]==10
    assert run["samples"]==["latency_warm","latency_A"]
    assert frozen["samples"]["latency_A"]==state["samples"]["latency_A"]
    assert not any(run.get(k) for k in ("cache_run","write_cache","audit"))
    assert paths==[str(root/"attempt-001/shard-00/timings.jsonl")]
    path = root/"summary.json"
    h = sha(path)
    assert h==get(root/"review.json")["details"]["time_summary"]
    clock = get(path)
    assert clock["health"]["status"]=="accepted" and not (root/"interference.jsonl").exists()
    return paths,clock,h


def main(path):
    import study as st
    from control import E,get,sha
    path = Path(path)
    state = get(path)
    cfg = state["config"]
    assert cfg==config(state["name"],cfg["timing"][0],cfg["quality"],cfg["arms"],cfg["pairs"])
    d = get(E/cfg["design"])
    assert d==design(cfg["arms"],cfg["pairs"]) and (p.SEED,p.REPS)==(42,2000)
    files = {k:st.manifest(k) for k in cfg["samples"]}
    assert state["samples"]=={k:sha(f) for k,f in files.items()}
    samples = p.manifests(files["A"],files["calibration"])
    assert len(samples)==12221 and sum(s["role"]=="A" for s in samples.values())==2381
    paths,clock,clock_sha = clock_input(state)
    lock = files["latency_A"]
    rows,arms,data = p.timing_data(samples,d,lock,paths)
    assert set(arms)==set(d["arms"]) and Counter(s["dataset"] for s in rows)==dict.fromkeys(SETS,100)
    assert all(s["sha256"]==samples[s["id"]]["sha256"] for s in rows)
    evidence = [p.digest(f) for f in paths]
    pred,sizes,gates,ignored = load(state,samples,data)
    st.check_stop()
    out = path.parent/"out"
    out.mkdir()
    with (out/"cases.jsonl").open("x") as cases:
        summary,details = p.quality(samples,pred,d,cases)
    st.check_stop()
    times,ratios = p.latency(samples,d,lock,paths)
    summary.update(timing=times,ratios=ratios,seed=p.SEED,resamples=p.REPS,split="A",
                   design=d,selected_counts=d["budgets"],ignored_prediction_rows=ignored)
    assert len(details["products"])==27
    point_check(samples,pred,summary,details)
    clock_check(summary,clock,data)
    checks = {}
    for tag in cfg["checks"]:
        st.check_stop()
        root,_,receipt,_ = st.info(tag)
        assert root.name==state["parents"][cfg["parents"].index(tag)]
        assert receipt["receipt"]==state["receipts"][tag]
        checks[tag] = compare(tag,summary,details,get(st.path_for(tag,"out/summary.json")),
                              get(st.path_for(tag,"out/details.json")))
    witnessed = {a for row in checks.values() for a in row["aliases"]}
    assert witnessed==set(arms)
    report = costs(samples,sizes,gates,data,times)
    with st.path_for("S109","out/cost.csv").open(newline="") as f:
        cost_checks = cost_control(report,list(csv.DictReader(f)))
    assert cost_checks==9*len(CORE)
    with (out/"cost.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,report[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(report)
    assert evidence==[p.digest(f) for f in paths]
    p.write(out/"summary.json",summary)
    p.write(out/"details.json",details)
    p.write(out/"audit.json",dict(samples=state["samples"],parents=state["receipts"],
        evaluator=state["code"]["paired.py"],scorer=state["code"][cfg["program"]],
        quality_sources=cfg["quality"],clock=cfg["timing"][0],clock_summary=clock_sha,
        timed_inputs=evidence,images=len(samples),predictions=len(samples)*len(arms),
        paired_images=len(rows),timed_requests=2*len(rows)*len(arms),cost_rows=len(report),
        controls=checks,cost_checks=cost_checks,ignored_prediction_rows=ignored,
        point_pairs=len(d["pairs"])*len(SETS),
        outputs=[p.digest(out/f) for f in cfg["outputs"] if f!="audit.json"]))


def export(name):
    import study as st
    import tables
    from control import E,get,sha,put
    with st.lock("timing",shared=True):
        src = st.path_for(name,"out/cost.csv")
        tables.exports(name)
        folder = E/"results"/name
        checks = get(folder/"source.json")
        target = folder/"cost.csv"
        target.write_bytes(src.read_bytes())
        assert sha(src)==sha(target)
        checks["tables"][target.name] = sha(src)
        put(folder/"source.json",checks)


if __name__=="__main__":
    if sys.argv[1]=="export":
        export(sys.argv[2])
    else:
        main(sys.argv[1])

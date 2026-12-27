"""D108j. Three-factor geometry attribution on development A only."""
from __future__ import annotations

from collections import defaultdict
import csv
from itertools import combinations, groupby, permutations
import math
import os
from pathlib import Path
import re
import sys

import numpy as np

import paired as p
from paired import check


ARMS = tuple(f"m108_{j:03b}" for j in range(8))
PAIRS = tuple((i,j) for i in range(8) for j in range(i))
BITS = {"W":4,"R":2,"L":1}
HALF = ("half_window","half_recovery")
GROUPS = (*p.LIMIT,"other_recall")
SPECS = tuple((mode,metric) for mode in ("own","fixed","recalibration","score")
              for metric in GROUPS) + (("rank","macro_auroc"),)
TABLES = ("cuts","cells","effects","transitions","attribution","leave_product")


def config(name="D108j"):
    return dict(name=name,kind="analysis",program="geometry_effects.py",decision="records/D108j.md",
                parents=["R108","S108"],pred=["R108"],samples=["A","calibration"],
                code=["paired.py","test_geometry_effects.py"],arms=list(ARMS),
                pairs=[[ARMS[i],ARMS[j]] for i,j in PAIRS],resamples=2000,seed=42,
                outputs=["summary.json",*(t+".csv" for t in TABLES)],reserve_bytes=100_000_000)


def marginals(z):
    """Return all six paths. The last two axes are order and W,R,L."""
    x = np.asarray(z,dtype=np.float64)
    check(x.shape[-1]==8,"eight cells required")
    out = np.empty((*x.shape[:-1],6,3))
    for j,order in enumerate(permutations(range(3))):
        start = 0
        for bit in order:
            end = start | (4>>bit)
            out[...,j,bit] = x[...,end]-x[...,start]
            start = end
    return out


def decompose(z):
    x = np.asarray(z,dtype=np.float64)
    path = marginals(x)
    total = x[...,7]-x[...,0]
    check(np.allclose(path.sum(-1),total[...,None],equal_nan=True,rtol=0,atol=1e-10),"path sum")
    phi = path.mean(-2)
    effects = {"total":total,**{key:phi[...,i] for i,key in enumerate(BITS)}}
    for a,b in combinations(BITS,2):
        i,j = BITS[a],BITS[b]
        k = 7-i-j
        name = a+b
        def diff(start):
            return (x[...,start+i+j]-x[...,start+j])-(x[...,start+i]-x[...,start])
        low,high = diff(0),diff(k)
        effects[name+"_0"],effects[name+"_1"] = low,high
        effects[name] = (low+high)/2
        if "WRL" not in effects:
            effects["WRL"] = high-low
        check(np.allclose(effects["WRL"],high-low,equal_nan=True,rtol=0,atol=1e-10),"third difference")
    check(np.allclose(phi.sum(-1),total,equal_nan=True,rtol=0,atol=1e-10),"Shapley identity")
    # R108. With 111 below 000, a positive margin means strictly more
    # than half of the net loss. Keep all draws, even a reversed diagonal.
    effects["half_window"] = total/2-phi[...,0]
    effects["half_recovery"] = (x[...,3]-x[...,7])+total/2
    return effects


def report_terms(contrasts,mode,metric):
    for key,series in contrasts.items():
        if key not in HALF or (mode,metric)==("own","recall"):
            yield key,series


def batch(sample,records):
    check(len(records)==8 and [r["arm"] for r in records]==list(ARMS),"arm order")
    positions,active,reads = {},{},{}
    for j,r in enumerate(records):
        check(all(sample[k]==r[k] for k in ("id","role","sha256"))
              and sample["role"] in ("A","calibration"),"sample")
        check(all(r[k]==sample[k] for k in ("group_id","label","tiny","product","dataset") if k in r),
              "sample metadata")
        check(r["selected"]==[] and r["defect"] is r["hit"] is None,"full canvas")
        check(all(type(r[k]) in (float,int) and math.isfinite(r[k]) for k in ("score","yes","no"))
              and r["score"]==r["yes"]-r["no"] and max(r["yes"],r["no"])<=0,"score")
        ph,h = r["position_hash"],r["active_sha"]
        check(all(re.fullmatch("[a-f0-9]{64}",v) for v in (ph,h)),"hash")
        check(positions.setdefault(j%2,ph)==ph and active.setdefault(j//2,h)==h,"geometry")
        value = r["yes"],r["no"]
        check(reads.setdefault((ph,h),value)==value,"equal input readout")
    check(positions[0]!=positions[1],"missing L intervention")
    return np.asarray([r["score"] for r in records],np.float64)


def load(state):
    import study as st
    cfg = config(state["name"])
    check(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="" and state["config"]==cfg,"CPU contract")
    check(state["samples"]=={k:st.sha(st.manifest(k)) for k in cfg["samples"]},"manifests")
    for i,tag in enumerate(cfg["parents"]):
        root,f,status,files = st.info(tag)
        check(state["parents"][i]==root.name and state["receipts"][tag]==status["receipt"]
              and f["samples"]==state["samples"],"parent")
        if tag=="R108":
            check(f["config"]["arms"]==list(ARMS) and f["config"]["samples"]==cfg["samples"],
                  "R108 arms")
            paths = files
        else:
            check(f["config"]["program"]=="paired.py" and f["config"]["pred"]==["R108","R97","R01"]
                  and f["receipts"]["R108"]==state["receipts"]["R108"]
                  and f["code"]["paired.py"]==state["code"]["paired.py"],"S108 source")
    samples = p.manifests(st.manifest("A"),st.manifest("calibration"))
    scores = {}
    for path in paths:
        st.check_stop()
        check(Path(path).name=="predictions.jsonl","R108 predictions")
        for sid,records in groupby(p.records([path]),lambda r:r["id"]):
            check(sid in samples and sid not in scores,"unknown or duplicate ID")
            scores[sid] = batch(samples[sid],list(records))
    check(scores.keys()==samples.keys() and len(samples)==12221
          and sum(r["role"]=="A" for r in samples.values())==2381,"coverage")
    summary = st.get(st.path_for("S108","out/summary.json"))
    details = st.get(st.path_for("S108","out/details.json"))
    check(summary["split"]=="A" and summary["seed"]==p.SEED==42 and summary["resamples"]==p.REPS==2000
          and all(summary["selected_counts"][arm]==0 for arm in ARMS),"scoring")
    check(set(map(tuple,cfg["pairs"]))<=set(map(tuple,summary["design"]["pairs"])),"S108 pairs")
    return samples,scores,summary,details


def product(rows,cal,scores,rng):
    w = p.weights(rows,rng[0])[0][:p.BASE]
    wc = p.weights(cal,rng[1])[0][:p.BASE]
    s = np.stack([scores[r["id"]] for r in rows])
    c = np.stack([scores[r["id"]] for r in cal])
    y = np.array([r["label"] for r in rows],bool)
    tiny = np.array([r["tiny"] for r in rows],bool)
    masks = np.stack((tiny,y,~y,y&~tiny))
    check(not np.any(tiny&~y) and not any(r["label"] for r in cal),"labels")
    cut = np.column_stack([p.thresholds(col,wc) for col in c.T])
    check(np.isfinite(cut).all() and np.array_equal(cut[0],np.sort(c,axis=0)[len(c)-len(c)//20-1]),
          "calibration")
    mass = w @ masks.T.astype(np.int32)
    own = np.empty((p.BASE,4,8),np.float64)
    raw = np.empty_like(own)
    auc = np.empty((p.BASE,8))
    at_ref = np.empty((p.BASE,4,len(PAIRS)))
    for j in range(8):
        alert = s[:,j]>cut[:,j,None]
        a,eligible = p.auc(s[:,j],y,w)
        check(np.array_equal(eligible,(mass[:,1]>0)&(mass[:,2]>0)),"AUC denominator")
        auc[:,j] = np.nan_to_num(a)
        for k,mask in enumerate(masks):
            own[:,k,j] = (w[:,mask]*alert[:,mask]).sum(1)
            raw[:,k,j] = (w[:,mask]*s[mask,j]).sum(1)
    for t,(i,j) in enumerate(PAIRS):
        fixed = s[:,i]>cut[:,j,None]
        for k,mask in enumerate(masks):
            at_ref[:,k,t] = (w[:,mask]*fixed[:,mask]).sum(1)
    zero = np.stack([own[:,:,0],*(at_ref[:,:,PAIRS.index((i,0))] for i in range(1,8))],axis=2)
    numerator = np.concatenate((own,zero,own-zero,raw,auc[:,None,:]),axis=1)
    den = np.column_stack((mass,mass,mass,mass,eligible)).astype(np.float64)
    return dict(num=numerator,den=den,pair=at_ref[:,:3],score=s,cut=cut,cal=c,masks=masks,
                wc_groups=len({r["group_id"] for r in cal}),groups=np.asarray([r["group_id"] for r in rows]))


def rates(num,den):
    v = p.divide(num,den[...,None])
    v[:,:12] *= 100
    v[:,16] *= 100
    return v


def _index(rows,*keys):
    idx = {tuple(r[k] for k in keys):r for r in rows}
    check(len(idx)==len(rows),"duplicate report key")
    return idx


def _equal(a,b):
    if a is None or b is None:
        check(a is None and b is None,"missing metric")
    else:
        check(math.isclose(a,b,rel_tol=0,abs_tol=1e-10),f"metric mismatch {a} vs {b}")


def verify_interval(reference,x):
    q = p.interval(x)
    check(q["valid"]==reference["valid"],"replicates")
    for key in ("point","lo","hi"):
        _equal(reference[key],q[key])


def verify_cuts(tables,d,b,part,report):
    c = part["cal"]
    check(report["calibration"]==len(c) and report["calibration_groups"]==part["wc_groups"],"support")
    for j,arm in enumerate(ARMS):
        t = part["cut"][:,j]
        check(report["thresholds"][arm]["point"]==t[0],"cut")
        verify_interval(report["thresholds"][arm],t)
        tables["cuts"].append(dict(dataset=d,product=b,arm=arm,calibration=len(c),
            groups=part["wc_groups"],above=int((c[:,j]>t[0]).sum()),equal=int((c[:,j]==t[0]).sum()),
            **p.interval(t)))


def verify_report(report,v,num,den,pair):
    quality = _index(report["quality"],"arm")
    comparisons = _index(report["pairs"],"candidate","reference")
    columns = (0,1,2,16)
    for i,arm in enumerate(ARMS):
        q = quality[arm,]
        for u in columns:
            metric = SPECS[u][1]
            check(q["denominator"][metric]==den[0,u],"denominator")
            _equal(q["numerator"][metric],num[0,u,i])
            verify_interval(q[metric],v[:,u,i])
        for m in p.METRICS[4:]:
            check(q["denominator"][m]==0 and q[m]["valid"]==0 and q[m]["point"] is None,
                  "unexpected mask endpoint")
    fixed = 100*p.divide(pair,den[:,:3,None])
    for t,(i,j) in enumerate(PAIRS):
        q = comparisons[ARMS[i],ARMS[j]]
        for u in columns:
            metric = SPECS[u][1]
            verify_interval(q[metric],v[:,u,i]-v[:,u,j])
            if u<3:
                verify_interval(q["fixed_threshold"][metric],fixed[:,u,t]-v[:,u,j])
    return comparisons


def transitions(tables,meta,parts,comparisons,v):
    s = np.concatenate([r["score"] for r in parts])
    t = np.concatenate([np.broadcast_to(r["cut"][0],r["score"].shape) for r in parts])
    gid = np.concatenate([r["groups"] for r in parts])
    for k,mask in enumerate(np.concatenate([r["masks"] for r in parts],axis=1)):
        info = dict(**meta,metric=GROUPS[k],n=int(mask.sum()),groups=len(set(gid[mask])))
        x,cut,g = s[mask],t[mask],gid[mask]
        own,fixed = x>cut,x>cut[:,[0]]
        for i,j in PAIRS:
            row = dict(**info,candidate=ARMS[i],reference=ARMS[j],
                       score_up=(x[:,i]>x[:,j]).sum(),score_down=(x[:,i]<x[:,j]).sum(),
                       score_equal=(x[:,i]==x[:,j]).sum())
            for label,a,b in (("own",own[:,i],own[:,j]),("fixed",fixed[:,i],fixed[:,j]),
                              ("at_reference",x[:,i]>cut[:,j],own[:,j])):
                up,down = a&~b,b&~a
                win,loss = (down,up) if k==2 else (up,down)
                row[label+"_rescued"] = int(win.sum())
                row[label+"_lost"] = int(loss.sum())
                row[label+"_changed_groups"] = len(set(g[up|down]))
                if k<3 and label=="own":
                    q = comparisons[ARMS[i],ARMS[j]]
                    check(q["transitions"][GROUPS[k]]==dict(n=len(x),rescued=int(win.sum()),
                                                             lost=int(loss.sum())),"transitions")
                    check(q["guard"][GROUPS[k]]["changed_groups"]==row["own_changed_groups"],"changed groups")
            # Differences between two single-arm calibration effects need not be binary.
            row["candidate_cut_up"] = (own[:,i]&~fixed[:,i]).sum()
            row["candidate_cut_down"] = (~own[:,i]&fixed[:,i]).sum()
            row["own_only_change"] = ((own[:,i]!=own[:,j])&(fixed[:,i]==fixed[:,j])).sum()
            row["fixed_only_change"] = ((fixed[:,i]!=fixed[:,j])&(own[:,i]==own[:,j])).sum()
            row["opposite_change"] = ((fixed[:,i]!=fixed[:,j])&(own[:,i]!=own[:,j])
                                      &(fixed[:,i]!=own[:,i])).sum()
            tables["transitions"].append(row)
        if not len(x):
            continue
        # Group contributions by the actual diagonal outcome even when inspecting
        # the other estimands. That fixes the images in all four explanations.
        hit = own if k!=2 else ~own
        cohorts = dict(all=np.ones(len(x),bool),rescued=hit[:,7]&~hit[:,0],
                       lost=~hit[:,7]&hit[:,0],stable=hit[:,7]==hit[:,0])
        for offset,z in enumerate((own,fixed,own.astype(int)-fixed,x)):
            mode = SPECS[4*offset][0]
            paths = marginals(z)
            phi = paths.mean(1)
            unit = 1 if mode=="score" else 100
            agg = decompose(v[0,4*offset+k])
            for j,axis in enumerate(BITS):
                _equal(agg[axis],unit*phi[:,j].mean())
                for key,m in cohorts.items():
                    values = phi[m,j]
                    row = dict(**info,mode=mode,axis=axis,cohort=key,images=int(m.sum()),
                               cohort_groups=len(set(g[m])),positive=int((values>0).sum()),
                               negative=int((values<0).sum()),zero=int((values==0).sum()))
                    row["contribution"] = unit*values.sum()/len(x)
                    row["path_conflict"] = int(((paths[m,:,j].min(1)<0)&(paths[m,:,j].max(1)>0)).sum())
                    tables["attribution"].append(row)


def estimates(tables,meta,v,den):
    contrasts = decompose(v)
    for u,(mode,metric) in enumerate(SPECS):
        info = dict(**meta,mode=mode,metric=metric,n=int(den[0,u]))
        for j,arm in enumerate(ARMS):
            tables["cells"].append(dict(**info,arm=arm,**p.interval(v[:,u,j])))
        for key,series in report_terms(contrasts,mode,metric):
            tables["effects"].append(dict(**info,term=key,**p.interval(series[:,u])))
    for series in contrasts.values():
        check(np.allclose(series[:,8:12],series[:,:4]-series[:,4:8],equal_nan=True,atol=1e-10,rtol=0),
              "calibration decomposition")


def omit(tables,ds,name,num,den,full,deleted):
    values = rates(num,den)[0]
    for i,j in PAIRS:
        old = deleted[ds,name,ARMS[i],ARMS[j]]
        for u in (0,1,2,16):
            _equal(old[SPECS[u][1]],values[u,i]-values[u,j] if den[0,u] else None)
    contrasts = decompose(values)
    for u,(mode,metric) in enumerate(SPECS):
        for term,t in report_terms(contrasts,mode,metric):
            main = full[term][u]
            point = t[u]
            row = dict(dataset=ds,removed=name,mode=mode,metric=metric,term=term,n=int(den[0,u]),
                       all_point=main if np.isfinite(main) else None)
            if np.isfinite(point):
                row.update(point=point,reversed=int(main*point<0 and min(abs(main),abs(point))>1e-10))
            tables["leave_product"].append(row)


def analyze(samples,scores,summary,details,stop=lambda:None):
    rng = [np.random.default_rng(seed) for seed in np.random.SeedSequence(p.SEED).spawn(2)]
    by = p.bucket(sorted(samples.values(),key=lambda r:r["id"]),lambda r:(*p.product(r),r["role"]))
    reports = _index(details["products"],"dataset","product")
    deleted = _index(details["leave_product"],"dataset","removed","candidate","reference")
    check(set(by)=={(*key,role) for key in reports for role in ("A","calibration")},"products")
    tables = defaultdict(list)
    overall = []
    for ds in sorted({d for d,_ in reports}):
        parts = {}
        for d,b in sorted(reports):
            if ds!=d:
                continue
            stop()
            r = product(by[d,b,"A"],by[d,b,"calibration"],scores,rng)
            parts[b] = r
            verify_cuts(tables,d,b,r,reports[d,b])
        check("ALL" not in parts and len(parts)>1,"products for deletion")
        for b in [*parts,"ALL"]:
            stop()
            local = [parts[b]] if b!="ALL" else list(parts.values())
            if b=="ALL":
                report = {k:[r for r in summary[k] if r["dataset"]==ds] for k in ("quality","pairs")}
            else:
                report = reports[ds,b]
            num,den,pair = (sum(r[key] for r in local) for key in ("num","den","pair"))
            values = rates(num,den)
            comparisons = verify_report(report,values,num,den,pair)
            meta = dict(dataset=ds,product=b)
            estimates(tables,meta,values,den)
            transitions(tables,meta,local,comparisons,values)
            if b=="ALL":
                overall.append(values)
                full = decompose(values[0])
                for name,r in parts.items():
                    omit(tables,ds,name,num[:1]-r["num"][:1],den[:1]-r["den"][:1],full,deleted)
    if len(overall)==2:
        equal = _index([r for r in summary["pairs"] if r["dataset"]=="equal"],"candidate","reference")
        average = sum(overall)/2
        for i,j in PAIRS:
            for u in (0,1,2,16):
                verify_interval(equal[ARMS[i],ARMS[j]][SPECS[u][1]],average[:,u,i]-average[:,u,j])
    check(set(tables)==set(TABLES),"outputs")
    return tables


def main(path):
    import study as st
    state = st.get(path)
    samples,scores,summary,details = load(state)
    check(len(details["products"])==27 and {r["dataset"] for r in samples.values()}=={"VisA","MVTec"},
          "S108 scope")
    tables = analyze(samples,scores,summary,details,st.check_stop)
    out = path.parent/"out"
    out.mkdir()
    for name,table in tables.items():
        fields = list(dict.fromkeys(k for r in table for k in r))
        with (out/(name+".csv")).open("x",newline="") as f:
            writer = csv.DictWriter(f,fields,lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    p.write(out/"summary.json",dict(name=state["name"],parents=state["parents"],receipts=state["receipts"],
        samples=state["samples"],arms=list(ARMS),products=len(details["products"]),
        split="A",diagnostic_only=True,images=2381,calibration=len(samples)-2381,
        s108_pairs=len(PAIRS),seed=p.SEED,resamples=p.REPS,rows={k:len(v) for k,v in tables.items()},
        outputs={f.name:st.sha(f) for f in sorted(out.iterdir())}))
    print("S108 intervals and transitions verified",len(PAIRS),"pairs")


if __name__=="__main__":
    main(Path(sys.argv[1]))

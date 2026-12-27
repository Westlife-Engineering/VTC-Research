"""D103. Group-preserving role permutations of normal scores. No anomaly scoring."""
from __future__ import annotations

import csv
from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from paired import check, write


P = "P61-160510"
ARMS = (P, "Full", "merger-only", "AP192", "ag", "uniform", "d8", "d16", "d8d16", "PKB_p")
PRIMARY = "d16"
SEED, REPS, BATCH = 42, 9999, 256
FILES = ["summary.json","compact.csv","products.csv","support.csv","leave_one.csv"]


def config(name="D103"):
    return dict(name=name, kind="analysis", program="normal_exchange.py",
                decision="records/R103.md", parents=["D95","D96"], pred=[],
                samples=["A","calibration"], outputs=FILES, arms=list(ARMS), primary=PRIMARY,
                seed=SEED, permutations=REPS, batch=BATCH,
                code=["paired.py","action_matrix.py","test_normal_exchange.py"],
                reserve_bytes=50_000_000)


def layout(rows):
    """Inspect full groups before removing non-normal members from the statistic."""
    groups = defaultdict(list)
    for i,row in enumerate(rows):
        check(row["role"] in ("A","calibration") and row["label"] in (0,1)
              and (row["role"]=="A" or not row["label"]), "scope")
        groups[row["group_id"]].append(i)
    normal = np.array([j for j,r in enumerate(rows) if not r["label"]],int)
    reverse = {j:i for i,j in enumerate(normal)}
    observed = np.array([rows[j]["role"]=="A" for j in normal],bool)
    check(len(observed)>0 and not observed.all(), "no normal calibration")
    by_size = defaultdict(list)
    info = {}
    for name in sorted(groups):
        ix = groups[name]
        size = len(ix)
        role, = {rows[i]["role"] for i in ix}
        bucket = info.setdefault(size,dict(size=size,a_groups=0,cal_groups=0,
                                 mixed_groups=0,mixed_normal=0,anomaly_only_groups=0))
        keep = [reverse[i] for i in ix if i in reverse]
        if len(keep)==size:
            bucket["a_groups" if role=="A" else "cal_groups"] += 1
            by_size[size].append(keep)
        elif keep:
            bucket["mixed_groups"] += 1
            bucket["mixed_normal"] += len(keep)
        else:
            bucket["anomaly_only_groups"] += 1
    strata = []
    for size,s in sorted(info.items()):
        na,nc = s["a_groups"],s["cal_groups"]
        s["movable"] = int(na>0 and nc>0)
        if s["movable"]:
            strata.append((np.asarray(by_size[size],int),na))
        s.update(a_normal=na*size+s["mixed_normal"],cal_normal=nc*size,
                 movable_a=na*size*s["movable"],movable_cal=nc*size*s["movable"])
    check(sum(v["a_normal"] for v in info.values())==observed.sum()
          and sum(v["cal_normal"] for v in info.values())==(~observed).sum(), "normal support")
    return normal,observed,strata,[info[s] for s in sorted(info)]


def draw(observed, strata, rng, n):
    """Uniform role assignments without replacement in each movable stratum."""
    selected = np.broadcast_to(observed,(n,len(observed))).copy()
    for ix,take in strata:
        order = rng.permuted(np.broadcast_to(np.arange(len(ix)),(n,len(ix))),axis=1)
        active = ix[order[:,:take]].reshape(n,-1)
        selected[:,ix.ravel()] = False
        selected[np.arange(n)[:,None],active] = True
    check((selected.sum(1)==observed.sum()).all(),"role count")
    return selected


def score(scores, selected, order):
    """Re-fit each threshold. Evaluate strict alarms on the selected normal rows."""
    a = int(selected[0].sum())
    n = len(scores)-a
    check(n>0 and selected.dtype==np.bool_ and selected.shape[1]==len(scores)
          and (selected.sum(1)==a).all(), "assignment size")
    ix = np.nonzero(selected)[1].reshape(len(selected),a)
    fp = np.empty((len(selected),scores.shape[1]),np.int32)
    # At worst every A observation precedes the (k+1)st largest calibration value.
    k = n//20
    for j in range(scores.shape[1]):
        prefix = order[:a+k+1,j]
        mass = np.cumsum(~selected[:,prefix],axis=1,dtype=np.int32)
        check((mass[:,-1]>k).all(), "order prefix")
        t = scores[prefix[(mass>k).argmax(axis=1)],j]
        fp[:,j] = (scores[ix,j]>t[:,None]).sum(axis=1)
    return fp


def simulate(rows, matrix, rng, reps=REPS, batch=BATCH, stop=lambda:None):
    """One product. All columns share a draw, the observed split is row zero."""
    normal,obs,strata,info = layout(rows)
    x = matrix[normal]
    check(matrix.shape==(len(rows),len(ARMS)) and matrix.dtype==np.float64
          and np.isfinite(x).all() and reps>0 and batch>0, "score matrix")
    order = np.argsort(-x,axis=0,kind="stable")
    counts = np.empty((reps+1,len(ARMS)),np.int32)
    counts[:1] = score(x,obs[None],order)
    for i in range(1,reps+1,batch):
        stop()
        chosen = draw(obs,strata,rng,min(batch,reps+1-i))
        counts[i:i+len(chosen)] = score(x,chosen,order)
    cal = x[~obs]
    cut = np.sort(cal,axis=0)[len(cal)-len(cal)//20-1]
    calls = x[obs]>cut
    check(np.array_equal(calls.sum(0),counts[0]), "direct threshold mismatch")
    group = [rows[i]["group_id"] for i in normal[obs]]
    products = []
    for j,arm in enumerate(ARMS):
        a,p = calls[:,j],calls[:,0]
        products.append(dict(arm=arm,cut=float(cut[j]),cal_n=len(cal),
            cal_ties=int((cal[:,j]==cut[j]).sum()),cal_fp=int((cal[:,j]>cut[j]).sum()),
            n=len(a),groups=len(set(group)),fp=int(a.sum()),p61_fp=int(p.sum()),
            both_fp=int((a&p).sum()),arm_only=int((a&~p).sum()),p61_only=int((~a&p).sum()),
            neither=int((~a&~p).sum()),changed_groups=len({g for g,diff in zip(group,a!=p) if diff})))
    return counts, products, info


def statistic(values, prefix, tails):
    """Permutation reference, excluding row zero from its quantiles."""
    obs = int(values[0])
    z = values[1:]
    low,mid,high = np.percentile(z,[2.5,50,97.5])
    avg = float(z.mean())
    result = dict(observed=obs,mean=avg,residual=obs-avg,
                  q025=float(low),median=float(mid),q975=float(high))
    if tails:
        lower = (1+int((z<=obs).sum()))/(1+len(z))
        upper = (1+int((z>=obs).sum()))/(1+len(z))
        result.update(p_less=lower,p_greater=upper,p_two=min(1.,2*min(lower,upper)))
    return {prefix+k:v for k,v in result.items()}


def holm(values):
    ordered = sorted(values,key=values.get)
    running, adjusted = 0.,{}
    for j,key in enumerate(ordered):
        running = max(running,(len(ordered)-j)*values[key])
        adjusted[key] = min(1.,running)
    return adjusted


def rollup(counts, observed, tails=True):
    """All counts include fixed A normals from mixed or unexchangeable strata."""
    rows = []
    for j,arm in enumerate(ARMS):
        cells = [p for p in observed if p["arm"] == arm]
        n = sum(p["n"] for p in cells)
        total = {k:sum(p[k] for p in cells) for k in
                 ("groups","cal_n","cal_fp","both_fp","arm_only","p61_only","neither","changed_groups")}
        actual = counts[:,j]
        gap = actual-counts[:,0]
        check(int(actual[0])==total["both_fp"]+total["arm_only"]
              and int(gap[0])==total["arm_only"]-total["p61_only"]
              and n==sum(total[k] for k in ("both_fp","arm_only","p61_only","neither")),
              "transition balance")
        row = dict(arm=arm,n=n,**total,**statistic(actual,"fp_",tails))
        if j:
            row.update(**statistic(gap,"gap_",tails),
                       observed_pp=100*int(gap[0])/n if n else None,
                       fpr_cap=n//100,fpr_pass=int(gap[0]<=n//100),
                       permutation_pass_fraction=float((gap[1:]<=n//100).mean()) if n else None)
        rows.append(row)
    return rows


def correct(rows):
    family = {}
    for i,row in enumerate(rows):
        family[i,"fp"] = row["fp_p_two"]
        if row["arm"]!=P:
            family[i,"gap"] = row["gap_p_two"]
    primary = {k:v for k,v in family.items() if k[1]=="gap" and rows[k[0]]["arm"]==PRIMARY}
    for (i,key),val in holm(family).items():
        rows[i][key+"_holm_all"] = val
    for (i,_),val in holm(primary).items():
        rows[i]["gap_holm_primary"] = val
    return len(primary),len(family)


def analyze(rows, matrix, products, stop, reps=REPS):
    tables = defaultdict(list)
    rng = np.random.default_rng(SEED)
    data = defaultdict(dict)
    for d,b,ai,ci in products:
        ix = np.sort(np.r_[ai,ci])
        records = [rows[i] for i in ix]
        check(b not in data[d] and all((r["dataset"],r["product"])==(d,b) for r in records),
              "product identity")
        fp,observed,support = simulate(records,matrix[ix],rng,reps=reps,stop=stop)
        data[d][b] = fp
        for v in support:
            tables["support"].append(dict(dataset=d,product=b,**v))
        for j,v in enumerate(observed):
            z = fp[:,j]
            tables["products"].append(dict(dataset=d,product=b,**v,
                fp_mean=float(z[1:].mean()),gap_mean=float((z[1:]-fp[1:,0]).mean())))
    for d,part in data.items():
        actual = [v for v in tables["products"] if v["dataset"]==d]
        total = sum(part.values())
        all_rows = rollup(total,actual)
        for r in all_rows:
            tables["compact"].append(dict(dataset=d,**r))
        for product,counts in part.items():
            rest = [v for v in actual if v["product"]!=product]
            omit = rollup(total-counts,rest,tails=False)
            for r,base in zip(omit,all_rows,strict=True):
                extra = dict(fp_residual_shift=r["fp_residual"]-base["fp_residual"])
                if r["arm"]!=P:
                    extra.update(gap_residual_shift=r["gap_residual"]-base["gap_residual"])
                tables["leave_one"].append(dict(dataset=d,omitted=product,**r,**extra))
    check(correct(tables["compact"])==(2,38), "test families")
    return tables


def source_check(compact, fronts, quality):
    """D95 fixed rows may be repeated across pools. D96 includes four extra cues."""
    observed = {(r["dataset"],r["arm"]):(r["n"],r["fp_observed"]) for r in compact}
    verified = set()
    for r in fronts:
        if r["kind"]=="fixed" and r["fixed_id"] in ARMS:
            key = r["dataset"],r["fixed_id"]
            check(observed[key]==(int(r["normal"]),int(r["fp"])), "D95 alarm drift")
            verified.add(key)
    check(verified=={k for k in observed if k[1] in ARMS[:6]}, "D95 scope")
    earlier = set()
    for r in quality:
        if r["metric"]=="fpr" and r["arm"] in ARMS:
            key = r["dataset"],r["arm"]
            check(key not in earlier and observed[key]==(int(r["denominator"]),float(r["numerator"])),
                  "D96 alarm drift")
            earlier.add(key)
    check(earlier=={k for k in observed if k[1] in (*ARMS[6:],P,"Full","uniform")}, "D96 scope")
    return len(verified),len(earlier)


def load(st,am,state):
    check(__debug__ and state["config"]==config(state["name"])
          and os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU study contract")
    check(state["samples"]=={k:st.sha(st.manifest(k)) for k in ("A","calibration")}, "manifest drift")
    for i,tag in enumerate(("D95","D96")):
        root,prev,status,_ = st.info(tag)
        check(root.name==state["parents"][i] and status["receipt"]==state["receipts"][tag]
              and all(prev["samples"][k]==v for k,v in state["samples"].items())
              and all(prev["code"][k]==state["code"][k] for k in ("paired.py","action_matrix.py")),
              "parent drift")
        if tag=="D96":
            check(prev["receipts"]["D95"]==state["receipts"]["D95"], "D96 D95 lineage")
    paths = dict(matrix=st.path_for("D95","out/matrix.npz"),scores=st.path_for("D96","out/scores.npz"),
                 fronts=st.path_for("D95","out/fronts.csv"),quality=st.path_for("D96","out/quality.csv"))
    rows,data = am.reload()
    with np.load(paths["scores"],allow_pickle=False) as z:
        names,readings = list(z["scorers"]),z["readings"]
        check(np.array_equal(z["ids"],data["ids"]) and len(names)==len(set(names))
              and readings.shape==(len(rows),len(names)) and np.isfinite(readings).all(),"D96 scores")
    fields = {name:readings[:,j] for j,name in enumerate(names)}
    for name in ARMS[:6]:
        values = data["scores"][:,am.INDEX[name]]
        if name in fields:
            check(np.array_equal(values,fields[name]), "shared score")
        fields[name] = values
    check(np.array_equal(fields["PKB_p"],data["cues"][:,am.CUES.index("PKB_p")]),"PKB source")
    return rows,np.column_stack([fields[a] for a in ARMS]),paths


def main(path):
    import study as st
    import action_matrix as am
    state = st.get(path)
    rows,matrix,paths = load(st,am,state)
    result = analyze(rows,matrix,am.grouped(rows),st.check_stop)
    with paths["fronts"].open(newline="") as f, paths["quality"].open(newline="") as g:
        verified = source_check(result["compact"],csv.DictReader(f),csv.DictReader(g))
    support = {}
    for d in am.DS:
        cells = [r for r in result["support"] if r["dataset"]==d]
        support[d] = {key:sum(r[key] for r in cells) for key in
                      ("a_normal","cal_normal","movable_a","movable_cal","mixed_normal","mixed_groups")}
        check(support[d]["a_normal"]==am.COUNTS[d][0], "normal denominators")
    out = path.parent/"out"
    out.mkdir()
    for name,table in result.items():
        fields = list(dict.fromkeys(k for row in table for k in row))
        with (out/(name+".csv")).open("x",newline="") as f:
            writer = csv.DictWriter(f,fields,lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    write(out/"summary.json",dict(split="A",diagnostic_only=True,seed=SEED,permutations=REPS,
          primary=PRIMARY,reference=P,holm_primary=2,holm_all=38,verified=list(verified),support=support,
          parents=state["parents"],receipts=state["receipts"],samples=state["samples"],
          tables={k:len(v) for k,v in result.items()},inputs={k:st.sha(v) for k,v in paths.items()},
          outputs={p.name:st.sha(p) for p in sorted(out.iterdir())}))
    check({p.name for p in out.iterdir()}==set(FILES),"outputs")
    print(support,verified,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))

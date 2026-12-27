"""D106. Compare sources at the original thresholds. Retrospective, normals only."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import math
import os
from pathlib import Path
import sys

import numpy as np

import normal_exchange as ne
import paired as p
from paired import check

ARM = ne.ARMS
JOINT = ("d16_AP192_and","d16_AP192_or")
METHODS = ARM+JOINT
X,Y = ARM.index("d16"),ARM.index("AP192")
SEED,REPS,BATCH = 42,9999,256
FILES = ["summary.json","compact.csv","products.csv","leave_one.csv"]
ROLE = "normal_dev"


def config(name="D106"):
    return dict(name=name,kind="analysis",program="source_gap.py",decision="records/D106.md",
        parents=["R106","D95","D96","D102a","D103","D101f"],pred=["R106"],
        samples=["A","calibration",ROLE],outputs=FILES,methods=list(METHODS),
        primary=["d16",ne.P],direction="A-normal_dev",weight="A common products",
        permutations=REPS,batch=BATCH,seed=SEED,
        code=["normal_exchange.py","paired.py","action_matrix.py","test_source_gap.py"],
        reserve_bytes=50_000_000)


def alarms(cal, query):
    """All twelve decisions. Fit only on independent normals. No ID tie breaks."""
    n = len(cal)
    for x in (cal,query):
        check(x.dtype==np.float64 and x.shape==(len(x),len(ARM)) and np.isfinite(x).all(),"matrix")
    check(n>0,"no calibration")
    k = n-1-n//20
    ordered = np.sort(cal,axis=0)
    values = np.vstack((cal,query))
    result = [values>ordered[k]]
    ranks = [np.searchsorted(ordered[:,j],values[:,j],side="left") for j in (X,Y)]
    boundaries = [dict(first_cut=float(t),first_ties=int((cal[:,j]==t).sum()))
                  for j,t in enumerate(ordered[k])]
    for combine,rule in ((np.minimum,np.logical_and),(np.maximum,np.logical_or)):
        joint = combine(*ranks)
        q = int(np.sort(joint[:n])[k])
        tx,ty = ordered[q,[X,Y]]
        hit = rule(values[:,X]>tx,values[:,Y]>ty)
        check(np.array_equal(hit,joint>q),"strict left rank")
        result.append(hit[:,None])
        boundaries.append(dict(first_cut=float(tx),second_cut=float(ty),q=q,
                          first_ties=int((cal[:,X]==tx).sum()),second_ties=int((cal[:,Y]==ty).sum())))
    all_hits = np.column_stack(result)
    for j,b in enumerate(boundaries):
        b.update(cal_n=n,cal_fp=int(all_hits[:n,j].sum()))
        check(b["cal_fp"]<=n//20,"calibration quota")
    return all_hits[n:],boundaries


def source_matrix(rows,other,records):
    """Validate new singletons and all original scalar readings before joining."""
    seen = {k:{r[k] for r in other} for k in ("id","group_id","sha256","pixel_sha")}
    for r in rows:
        check(r["role"]==ROLE and r["split"]=="dev" and r["label"]==0,"development identity")
        for k,values in seen.items():
            check(isinstance(r[k],str) and r[k] and r[k] not in values,"overlap: "+k)
            values.add(r[k])
    lookup = {r["id"]:j for j,r in enumerate(rows)}
    scores = np.full((len(rows),len(ARM)),np.nan)
    for r in records:
        check(r["id"] in lookup and r["arm"] in ARM,"unregistered prediction")
        i,j = lookup[r["id"]],ARM.index(r["arm"])
        check(all(r[k]==rows[i][k] for k in ("sha256","role"))
              and all(k not in r or r[k]==rows[i][k] for k in ("group_id","product","dataset","label")),
              "prediction identity")
        v = r["score"]
        check(np.isnan(scores[i,j]) and type(v) in (int,float) and math.isfinite(v),"score or duplicate")
        scores[i,j] = v
    check(np.isfinite(scores).all(),"missing prediction")
    return scores


def simulate(query,dev,calls,rng,reps=REPS,batch=BATCH,stop=lambda:None):
    """Freeze all calls. Only pure singleton groups can trade with normal_dev."""
    sizes = Counter(r["group_id"] for r in query+dev)
    check(all(r["role"]=="A" and r["label"] in (0,1) for r in query)
          and all(r["role"]==ROLE and not r["label"] and sizes[r["group_id"]]==1 for r in dev),"groups")
    check(calls.dtype==np.bool_ and calls.shape==(len(query)+len(dev),len(METHODS)),"calls")
    keep = [i for i,r in enumerate(query) if not r["label"]]
    n,m = len(keep),len(dev)
    a,b = calls[keep],calls[len(query):]
    mobile = [i for i,j in enumerate(keep) if sizes[query[j]["group_id"]]==1]
    active = len(mobile) if m else 0
    support = dict(a_n=n,dev_n=m,a_groups=len({query[i]["group_id"] for i in keep}),
                   movable_a=active,movable_dev=m if active else 0,included=int(n*m>0))
    cells = []
    for j,name in enumerate(METHODS):
        row = dict(arm=name,**support)
        for prefix,x in (("a",a),("dev",b)):
            u,v = x[:,j],x[:,0]
            for key,z in (("fp",u),("both",u&v),("only",u&~v),("p61_only",~u&v)):
                row[prefix+"_"+key] = int(z.sum())
        cells.append(row)
    if not n or not m:
        return None,cells
    check(reps>0 and batch>0,"permutations")
    joined = np.vstack((a,b)).astype(np.int32)
    selected = np.arange(n+m)<n
    strata = [(np.array(mobile+list(range(n,n+m)))[:,None],active)] if active else []
    fp = np.empty((reps+1,len(METHODS)),np.int32)
    fp[0] = a.sum(0)
    for i in range(1,reps+1,batch):
        stop()
        assignment = ne.draw(selected,strata,rng,min(batch,reps+1-i))
        fp[i:i+len(assignment)] = assignment.astype(np.int32) @ joined
    return (n,m,fp,joined.sum(0)),cells


def statistic(units,denominator):
    """Integer numerator comparisons include all ties, even across unequal weights."""
    obs = int(units[0])
    z = units[1:]
    left = (1+int((z<=obs).sum()))/len(units)
    right = (1+int((z>=obs).sum()))/len(units)
    samples = 100*np.asarray(z,np.float64)/float(denominator)
    lo,med,hi = np.percentile(samples,[2.5,50,97.5])
    return dict(delta_pp=100*obs/denominator,mean_pp=float(samples.mean()),q025_pp=float(lo),
                median_pp=float(med),q975_pp=float(hi),p_less=left,p_greater=right,
                p_two=min(1.,2*min(left,right)))


def aggregate(dataset,parts):
    """Use Python integers for the potentially large LCM of development denominators."""
    check(len(parts)>1,"deletion needs two common products")
    scale = math.lcm(*(m for n,m,_,_ in parts.values()))
    n = sum(t[0] for t in parts.values())
    m = sum(t[1] for t in parts.values())
    # D is the number of development false alarms standardized to A, times scale.
    A = sum(fp.astype(np.int64) for _,_,fp,_ in parts.values())
    D = sum((total-fp).astype(object)*(na*(scale//nd)) for na,nd,fp,total in parts.values())
    raw = sum(total-fp[0] for _,_,fp,total in parts.values())
    observed = A[0].astype(object)*scale-D[0]
    rows,leave = [],[]
    for j,name in enumerate(METHODS):
        for estimand in (("arm","gap") if j else ("arm",)):
            def contrast(x):
                return x[...,j] if estimand=="arm" else x[...,j]-x[...,0]
            a = int(contrast(A[0]))
            v = int(contrast(D[0]))
            units = contrast(A).astype(object)*scale-contrast(D)
            meta = dict(dataset=dataset,arm=name,estimand=estimand)
            source = dict(a_n=n,dev_n=m,a_count=a,dev_count=int(contrast(raw)),
                          a_pp=100*a/n,dev_std_pp=100*v/(scale*n))
            row = dict(**meta,**source,**statistic(units,n*scale))
            rows.append(row)
            check(int(units[0])==int(contrast(observed))==a*scale-v,"paired statistic")
            for prod,(na,nd,fp,total) in parts.items():
                aa = a-int(contrast(fp[0]))
                vv = v-int(contrast(total-fp[0]))*na*(scale//nd)
                gap = aa*scale-vv
                leave.append(dict(**meta,omitted=prod,a_n=n-na,dev_n=m-nd,
                          a_pp=100*aa/(n-na),dev_std_pp=100*vv/((n-na)*scale),
                          delta_pp=100*gap/((n-na)*scale),all_delta_pp=row["delta_pp"],
                          reversed=int(gap*int(units[0])<0)))
    return rows,leave


def correct(rows):
    all_p = {i:r["p_two"] for i,r in enumerate(rows)}
    primary = {i:r["p_two"] for i,r in enumerate(rows)
               if r["arm"]=="d16" and r["estimand"]=="gap"}
    for i,v in ne.holm(all_p).items():
        rows[i]["holm_all"] = v
    for i,v in ne.holm(primary).items():
        rows[i]["holm_primary"] = v
    return len(primary),len(all_p)


def analyze(rows,scores,products,dev,z,prior,checks,stop,reps=REPS):
    """Replay all prior A alarms for identity only. Only normal outcomes enter tables."""
    groups = p.bucket(range(len(dev)),lambda i:p.product(dev[i]))
    by_ds = defaultdict(dict)
    tables = defaultdict(list)
    rng = np.random.default_rng(SEED)
    seen = set()
    for d,b,ai,ci in products:
        ix = groups.pop((d,b),[])
        query = [rows[i] for i in ai]
        new = [dev[i] for i in ix]
        check(all(p.product(r)==(d,b) and r["role"]=="calibration" and not r["label"]
                  for r in (rows[i] for i in ci)) and all(p.product(r)==(d,b) for r in query),"product")
        calls,bounds = alarms(scores[ci],np.vstack((scores[ai],z[ix])))
        check(np.array_equal(prior[ai],calls[:len(ai)].astype(np.int8)*2-1)
              and (prior[ci]==0).all(),"D102a alarm mismatch")
        part,cells = simulate(query,new,calls,rng,reps=reps,stop=stop)
        if part is not None:
            check(b not in by_ds[d],"duplicate product")
            by_ds[d][b] = part
        for row,bound in zip(cells,bounds,strict=True):
            arm = row["arm"]
            if arm in ARM:
                key = d,b,arm
                old = checks[key]
                check(key not in seen and float(old["cut"])==bound["first_cut"],"D103 threshold")
                seen.add(key)
                pairs = dict(n=row["a_n"],groups=row["a_groups"],cal_n=bound["cal_n"],
                    cal_ties=bound["first_ties"],cal_fp=bound["cal_fp"],fp=row["a_fp"],
                    both_fp=row["a_both"],arm_only=row["a_only"],p61_only=row["a_p61_only"])
                check(all(int(old[k])==v for k,v in pairs.items()),"D103 product mismatch")
            tables["products"].append(dict(dataset=d,product=b,**row,**bound))
    check(not groups and seen==set(checks),"unmatched source checks")
    for d,parts in by_ds.items():
        rows_out,leave = aggregate(d,parts)
        den = sum(block[0] for block in parts.values())
        for r in tables["products"]:
            if r["dataset"]!=d:
                continue
            r["weight"] = r["a_n"]/den if r["included"] else 0.
            if r["included"]:
                r["delta_pp"] = 100*(r["a_fp"]/r["a_n"] - r["dev_fp"]/r["dev_n"])
                if r["arm"]!=ne.P:
                    r["gap_delta_pp"] = 100*((r["a_only"]-r["a_p61_only"])/r["a_n"]
                                           -(r["dev_only"]-r["dev_p61_only"])/r["dev_n"])
        tables["compact"].extend(rows_out)
        tables["leave_one"].extend(leave)
    check(correct(tables["compact"])==(2,46),"Holm families")
    return tables


def load(st,am,state):
    check(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
          and state["config"]==config(state["name"]),"study scope")
    cfg = state["config"]
    check(state["samples"]=={k:st.sha(st.manifest(k)) for k in cfg["samples"]},"manifests")
    meta = {}
    for i,tag in enumerate(cfg["parents"]):
        root,f,status,files = st.info(tag)
        check(root.name==state["parents"][i] and status["receipt"]==state["receipts"][tag],"parent")
        if tag=="R106":
            check(f["samples"]=={ROLE:state["samples"][ROLE]} and f["config"]["stage"]=="origin"
                  and f["config"]["level"]=="complete" and set(f["config"]["arms"])==set(ARM),
                  "complete R106 only")
            predictions = files
        else:
            check(all(f["samples"][k]==state["samples"][k] for k in ("A","calibration")),"prior split")
            check(meta["R106"]["cpu"][tag]==dict(run_id=root.name,receipt=status["receipt"]),"R106 lineage")
        meta[tag] = f
    for tag in ("D102a","D103"):
        check(meta[tag]["receipts"]=={t:state["receipts"][t] for t in ("D95","D96")},"common provenance")
    for source in ("action_matrix.py","paired.py","normal_exchange.py"):
        check(meta["D103"]["code"][source]==state["code"][source],"D103 code")
    rows,scores,_ = ne.load(st,am,meta["D103"])
    check(all((r["official"],r["split"])==(("test","test") if r["role"]=="A"
              else ("train","cal")) for r in rows),"A/cal origins")
    exclusions = {k:st.manifest(k) for k in ("support","scale","latency_warm")}
    dev = sorted(p.records([st.manifest(ROLE)]),key=lambda r:r["id"])
    check(Counter(r["dataset"] for r in dev)=={"VisA":1313,"MVTec":228}
          and all(r["official"]=="train" and not r["tiny"] and r["mask"] is None for r in dev),
          "train-origin cohort")
    check({p.product(r) for r in dev}=={p.product(r) for r in rows}-{("MVTec","toothbrush")},
          "development coverage")
    check(predictions and all(Path(f).name=="predictions.jsonl" for f in predictions),"R106 files")
    z = source_matrix(dev,rows+list(p.records(exclusions.values())),p.records(predictions))
    with np.load(st.path_for("D102a","out/alarms.npz"),allow_pickle=False) as data:
        names = data["methods"].tolist()
        check(len(set(names))==len(names) and set(METHODS)<=set(names)
              and data["alarms"].shape==(len(rows),len(names))
              and np.array_equal(data["ids"],[r["id"] for r in rows]),"D102a axes")
        prior = data["alarms"][:,[names.index(a) for a in METHODS]]
    with st.path_for("D103","out/products.csv").open(newline="") as f:
        checks = {}
        for r in csv.DictReader(f):
            key = r["dataset"],r["product"],r["arm"]
            check(key not in checks,"duplicate D103 row")
            checks[key] = r
    return rows,scores,dev,z,prior,checks,{key:st.sha(v) for key,v in exclusions.items()}


def main(path):
    import study as st
    import action_matrix as am
    state = st.get(path)
    rows,scores,dev,z,prior,checks,excluded = load(st,am,state)
    tables = analyze(rows,scores,am.grouped(rows),dev,z,prior,checks,st.check_stop)
    support = {}
    for d in am.DS:
        cells = [r for r in tables["products"] if r["dataset"]==d and r["arm"]==ne.P]
        missing = [r["product"] for r in cells if not r["included"]]
        check(missing==(["toothbrush"] if d=="MVTec" else []),"unmatched products")
        support[d] = dict(excluded=missing,common=sum(r["included"] for r in cells),
            a_total=sum(r["a_n"] for r in cells),a_used=sum(r["a_n"]*r["included"] for r in cells),
            dev_used=sum(r["dev_n"]*r["included"] for r in cells),
            movable_a=sum(r["movable_a"] for r in cells),movable_dev=sum(r["movable_dev"] for r in cells))
        check(support[d]["a_total"]==am.COUNTS[d][0],"normal denominator")
    st.check_stop()
    out = path.parent/"out"
    out.mkdir()
    for name,table in tables.items():
        fields = list(dict.fromkeys(k for r in table for k in r))
        with (out/(name+".csv")).open("x",newline="") as f:
            writer = csv.DictWriter(f,fields,lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    p.write(out/"summary.json",dict(name=state["name"],retrospective=True,seed=SEED,
        permutations=REPS,holm_primary=2,holm_all=46,reference=ne.P,primary="d16",
        support=support,parents=state["parents"],receipts=state["receipts"],samples=state["samples"],
        exclusions=excluded,d103_checks=len(checks),d102a_checks=len(METHODS)*sum(r["role"]=="A" for r in rows),
        tables={k:len(t) for k,t in tables.items()},outputs={f.name:st.sha(f) for f in sorted(out.iterdir())}))
    check({f.name for f in out.iterdir()}==set(FILES),"outputs")
    print(support)


if __name__=="__main__":
    main(Path(sys.argv[1]))

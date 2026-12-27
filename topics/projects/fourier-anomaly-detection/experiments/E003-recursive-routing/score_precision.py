"""D86. Diagnostic sensitivity of strict alarms to collapsing tiny numerical gaps."""
from __future__ import annotations
from collections import Counter, defaultdict
import math
import os
from pathlib import Path
import sys

import paired
from paired import check, label, product, write
import study as st
from tables import output


SCALE = 1 << 16
BASE = "P61-160510"
COMMON = [BASE, "merger-only", "ag", "A192", "b6_p_bin"]
GATES = ["r64_all_ub","r84_b_pin","r87_ft_full","r87_ft_pin","r87_tf_full","r87_tf_pin",
         "r66_typical_uen_mad","r87_tt_pin","r64_no16_ub","r87_t_base","r84_b_shift","r87_tt_shift"]
CODES = ["r79_"+x for x in ("raw4","mixed4","raw8","mixed8","index","center")]
ARMSETS = {"S27":["r27_zero"], "S46":["r46_raw_only"], "S74":["r74_random","r74_vote"],
           "S79":CODES, "S87":GATES}
ARMS = [*COMMON, "c18_p_j", *(a for group in ARMSETS.values() for a in group)]
PRED = ["R01", "G06", "R19", "R27", "R46", "R74", "R79", "G64", "G66", "G84", "G87"]
METRICS = {"tiny_recall": ("tiny",), "recall": ("tiny","other"), "fpr": ("normal",)}
FILES = ["summary.json","pooled.csv","products.csv","thresholds.csv","paired.csv","cases.csv"]


def config():
    return dict(name="D86", kind="analysis", program="score_precision.py", decision="records/D86.md",
                samples=["A","calibration"], pred=PRED, parents=PRED+list(ARMSETS), arms=ARMS, scale=SCALE,
                outputs=FILES, reserve_bytes=100_000_000,
                code=["frontend.py","impact.py","paired.py","tables.py","test_score_precision.py"])


def snap(x):
    check(math.isfinite(x),"nonfinite score")
    return round(x*SCALE)/SCALE


def boundary(scores):
    n = len(scores)
    check(n > 0,"no calibration")
    k = (19*n+19)//20
    cut = sorted(scores)[k-1]
    coarse = sorted(map(snap,scores))[k-1]
    check(coarse == snap(cut),"nonmonotone transform")
    before = sum(x == cut for x in scores)
    after = sum(snap(x) == coarse for x in scores)
    return cut, dict(calibration=n, rank=k, cut=repr(cut), coarsened=repr(coarse),
                     cut_ties=before, coarse_ties=after,
                     above=sum(x>cut for x in scores), coarse_above=sum(snap(x)>coarse for x in scores))


def changes(s,cut):
    old, new = s > cut, snap(s) > snap(cut)
    near = 0 < s-cut <= 1/SCALE
    check(new <= old and (old == new or near) and (old != new) == (s > cut and snap(s) == snap(cut)),
          "rounding alarm implication")
    return Counter(n=1, alarm=int(old), coarsened=int(new), collapsed=int(old != new),
                   strict_near=int(near), equal=int(s == cut), equal_new=int(snap(s) == snap(cut)),
                   score_changed=int(snap(s) != s), below_near=int(0 < cut-s <= 1/SCALE))


def load(state):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and state["config"]==config(),"wrong study")
    ms = [st.manifest(k) for k in state["config"]["samples"]]
    check(state["samples"] == {p.stem:st.sha(p) for p in ms}, "sample scope")
    ids = paired.manifests(*ms)
    roots, ref, obs, signatures, methods, source = [], {}, {}, {}, {}, {}
    for tag in PRED:
        st.check_stop()
        root,f,status,paths = st.info(tag)
        check(all(f["samples"][k] == v for k,v in state["samples"].items()),"prediction scope")
        roots.append(root.name)
        ref[tag] = status["receipt"]
        chosen = [p for p in paths if Path(p).name=="predictions.jsonl"]
        check(chosen, "empty source")
        for j,r in enumerate(paired.records(chosen)):
            if j % 10000 == 0:
                st.check_stop()
            i,a = r["id"],r["arm"]
            check(i in ids,"foreign prediction")
            if a not in ARMS:
                continue
            check((i,a) not in obs and source.setdefault(a,tag) == tag,"replicate or wrong source")
            expected = ids[i]
            check(all(r[k] == expected[k] for k in ("id","role","sha256","dataset","product","tiny","label","group_id")
                      if k in r),"source sample")
            signature = tuple(r[k] for k in ("visual_hash","ids_hash","mask_hash","position_hash_full","grid","n","text_rows"))
            check(signatures.setdefault(i,signature) == signature,"common input")
            check(r["k"] == len(r["selected"]) == len(r["order"]) == 192
                  and r["selected"] == sorted(set(r["order"])) and 0 <= r["selected"][0] <= r["selected"][-1] < 576,
                  "wrong visual budget")
            s = r["score"]
            check(r["yes"] - r["no"] == s and math.isfinite(s) and r["branch"],"invalid readout")
            obs[i,a] = (s,r["branch"])
    check(len(obs) == len(ARMS)*len(ids) and len(source) == len(ARMS), "partial observations")
    for tag, arms in ARMSETS.items():
        root,f,status,_ = st.info(tag)
        check(f["samples"] == state["samples"],"score sample lineage")
        roots.append(root.name)
        ref[tag] = status["receipt"]
        use = [*COMMON,*arms] + ([] if tag == "S87" else ["c18_p_j"])
        check(all(f["receipts"][source[a]] == ref[source[a]] for a in use),"scored source")
        methods[tag] = (use, st.get(st.path_for(tag,"out/summary.json")),
                        st.get(st.path_for(tag,"out/details.json"))["products"])
    check(roots == state["parents"] and ref == state["receipts"],"registration")
    return ids, obs, source, methods


def summarize(ids, obs, arms):
    table, cuts, thresholds, cases = defaultdict(Counter), {}, [], []
    for (ds,p), rows in sorted(paired.bucket(ids.values(), product).items()):
        st.check_stop()
        for a in arms:
            cal = [obs[r["id"],a][0] for r in rows if r["role"]=="calibration"]
            cut, detail = boundary(cal)
            cuts[ds,p,a] = cut
            thresholds.append(dict(dataset=ds,product=p,arm=a,**detail))
            for r in rows:
                if r["role"] != "A":
                    continue
                sid, kind = r["id"], label(r)
                s, branch = obs[sid,a]
                check(p != "*" and branch != "*","reserved key")
                counts = changes(s,cut)
                for q in (p,"*"):
                    for b in (branch,"*"):
                        for k in (kind,"all"):
                            table[ds,q,a,b,k].update(counts)
                if counts["strict_near"]:
                    cases.append(dict(dataset=ds,product=p,id=sid,arm=a,branch=branch,size=kind,
                                      score=repr(s),cut=repr(cut),delta=repr(s-cut),dropped=counts["collapsed"]))
    return table, cuts, thresholds, cases


def metric(table, ds,p,a,m):
    c = Counter()
    for kind in METRICS[m]:
        c.update(table.get((ds,p,a,"*",kind),{}))
    return c


def verify(methods, table, cuts):
    seen = set()
    n = 0
    for tag,(use, summary, products) in methods.items():
        check(summary["split"]=="A","split")
        product_keys = {product(x) for x in products}
        check(len(product_keys) == len(products) == 27, "product list")
        for p in [*products,summary]:
            q = p.get("product","*")
            ds = {p["dataset"]} if q!="*" else {"MVTec","VisA"}
            expected = {(d,a) for d in ds for a in use}
            for row in p["quality"]:
                d,a = row["dataset"],row["arm"]
                if d == "equal" or a not in use:
                    continue
                check((d,a) in expected, "unexpected score")
                expected.remove((d,a))
                if q != "*":
                    check(p["thresholds"][a]["point"] == cuts[d,q,a], "raw cutoff")
                    seen.add((d,q,a))
                for m in METRICS:
                    c = metric(table,d,q,a,m)
                    check(c["n"] == row["denominator"][m] and c["alarm"] == row["numerator"][m],
                          "raw score counts")
                    n += 1
            check(not expected,"incomplete scores")
    check(seen == set(cuts),"incomplete threshold verification")
    return n


def guard(x,y,m,exclude=None):
    c,r = Counter(x),Counter(y)
    if exclude:
        c.subtract(exclude[0])
        r.subtract(exclude[1])
    n = c["n"]
    check(n == r["n"] and n >= 0,"paired sample")
    if not n:
        return None
    sign = -1 if m == "fpr" else 1
    limit = 1 if m == "fpr" else 2
    delta,coarse = ((c[k]-r[k]) for k in ("alarm","coarsened"))
    return dict(n=n, diff=delta, diff_new=coarse, point=100*delta/n, new=100*coarse/n,
                passed=sign*100*delta >= -limit*n, passed_new=sign*100*coarse >= -limit*n)


def pairs(table, cuts):
    for d in sorted({k[0] for k in cuts}):
        products = sorted({p for ds,p,a in cuts if ds==d})
        for a in ARMS:
            if a == BASE:
                continue
            for m in METRICS:
                x,y = (metric(table,d,"*",j,m) for j in (a,BASE))
                row = guard(x,y,m)
                omit = {p:guard(x,y,m,[metric(table,d,p,j,m) for j in (a,BASE)]) for p in products}
                check(None not in omit.values(),"undefined omission")
                yield dict(dataset=d,arm=a,reference=BASE,metric=m,**row,
                           raw_failures=[p for p,q in omit.items() if not q["passed"]],
                           new_failures=[p for p,q in omit.items() if not q["passed_new"]],
                           changed_omissions=[p for p,q in omit.items() if q["passed"] != q["passed_new"]])


def main(path):
    state = st.get(path)
    ids,obs,src,methods = load(state)
    table,cuts,thresholds,cases = summarize(ids,obs,ARMS)
    checked = verify(methods,table,cuts)
    out = path.parent/"out"
    out.mkdir()
    rows = [dict(dataset=d,product=p,arm=a,branch=b,size=k,**c)
            for (d,p,a,b,k),c in sorted(table.items())]
    for name, subset in (("pooled",True),("products",False)):
        output(out,name,(r for r in rows if (r["product"]=="*")==subset))
    output(out,"thresholds",thresholds)
    output(out,"paired",pairs(table,cuts))
    output(out,"cases",cases)
    if not cases:
        (out/"cases.csv").write_text("dataset,product,id,arm,branch,size,score,cut,delta,dropped\n")
    write(out/"summary.json",dict(samples=state["samples"],receipts=state["receipts"],inputs=src,
          scale=SCALE, rows=len(obs), verified=checked, cases=len(cases),
          outputs={f:st.sha(out/f) for f in FILES[1:]}))
    print(len(obs),"rows",checked,"verified counts",len(cases),"near-boundary alarms",flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

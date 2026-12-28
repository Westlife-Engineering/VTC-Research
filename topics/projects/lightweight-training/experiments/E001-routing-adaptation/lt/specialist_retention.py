"""A13f. Post-hoc 96 to 192 step contrasts on frozen anchor and selection predictions only."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

from . import fit_choice as fc, fit_null as fn, fit_read, fit_recall
from .locks import ROOT, digest, disk
from .records import new
from .score_io import NAMES, NONE, check, unique_keys

SOURCE = ROOT/"scores/a13-select-20261228T122218Z-gpu41-7ae9db04-46aa-448b-99ea-69a911221889"
LOCK = "b9a5aee3528d00b41ef85dbff9385698cc130de8e58134013c70a6a59747130f"
PANELS = {"anchor": ("a13_anchor192", 192), "select": ("a6_select", 576)}
ARMS = [(a,r,m) for a in ("m512","t320") for r in ("wide","div") for m in ("base","slow")]
STATES = ("visible","normal","invisible")
BITS = ("vis_alarm","singles","joint_strict","type_strict","loc_strict")
FIELDS = ("vis","type","loc")


def verified(path, expected):
    check(path.resolve() == path, "unexpected path")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == expected, f"digest mismatch {path}")
    return raw.decode().splitlines()


def sources():
    report = json.loads("\n".join(verified(SOURCE/"summary.json", LOCK)))
    check(report["stage"] == "select" and report["choice"] is None
          and (report["seed"],report["draws"]) == (fc.SEED,fc.DRAWS), "wrong source")
    for name in ("fit_choice","fit_null","fit_read","fit_recall","score_io"):
        check(digest(Path(__file__).with_name(name+".py")) == report["modules"][name], "scorer drift")

    def table(name):
        rows = {}
        for row in csv.DictReader(verified(SOURCE/name, report["outputs"][name])):
            if row["step"] in ("96","192"):
                k = row["arch"],row["route"],row["mode"],int(row["step"])
                check(k not in rows, "duplicate input")
                rows[k] = row
        check(set(rows) == {(*a,t) for a in ARMS for t in (96,192)}, "incomplete grid")
        return rows

    src = table("sources.csv")
    for key,s in src.items():
        check(s["stage"] == "select" and s["label"] == "A13-select-"+"-".join(map(str,key))
              and Path(s["run"]).name == s["run"] and s["predictions"] == "2304", "unexpected replay")
    check(len({s["run"] for s in src.values()}) == 16, "duplicate replay")
    return src, {"anchor":table("training.csv"), "select":table("metrics.csv")}


def item(pred):
    """Reconstruct the accepted three questions from their stored menus and answers."""
    v = pred[0]
    product,kind,_ = v["group_id"].split("/",2)
    visible = v["option_order"][v["target"]] == "Yes"
    check(kind in ("OK","NG") and (kind == "NG" or not visible), "status")
    state = "visible" if visible else "normal" if kind == "OK" else "invisible"
    questions = {}
    for field,p in zip(FIELDS,pred,strict=True):
        ids = p["option_order"]
        check(p["field"] == field and set(ids) == set(NAMES[field]) and len(set(ids)) == len(ids)
              and p["group_id"] == p["object_id"] == v["group_id"]
              and p["view_id"] == v["view_id"] and p["support_view_ids"] == v["support_view_ids"]
              and 0 <= p["target"] < len(ids), "question alignment")
        letters = "ABCDEFGHI"[:len(ids)]
        questions[field] = dict(letters=letters,option_ids=dict(zip(letters,ids)),
                                answer=letters[p["target"]],target=p["target"])
    x = fit_read.observation(dict(visibility=state,questions=questions),pred)
    for field,p in zip(FIELDS[1:],pred[1:],strict=True):
        ids,z,t = p["option_order"],p["logits"],p["target"]
        gate,attr = fn.factor(ids,z,t,visible)
        check(abs(x[field+"_ce"]-gate-attr) <= fn.TOL, "conditional CE identity")
        x[field+"_conditional"] = attr
        x[field+"_null_minus_truth"] = z[ids.index(NONE)]-z[t]
        x[field+"_gate"] = gate
    x["binary"] = (x["vis_ce"]+x["type_gate"]+x["loc_gate"])/3
    x["specific"] = (x["type_conditional"]+x["loc_conditional"])/3
    check(abs(x["ce"]-x["binary"]-x["specific"]) <= fn.TOL, "item CE identity")
    return (product,state), x


def replay(s, locks):
    lines = verified(ROOT/"runs"/s["run"]/"pred.jsonl", s["prediction_sha256"])
    check(len(lines) == 2304, "wrong record count")
    records = [json.loads(l,object_pairs_hook=unique_keys) for l in lines]
    check(len({p["group_id"] for p in records}) == 768 and
          len({p["question_id"] for p in records}) == len(lines), "duplicate object or question")
    common = ("question_id","prompt_sha256","group_id","view_id","support_view_ids","option_order","target")
    signature = fit_read.sha([[p[k] for k in common] for p in records])
    check(locks.setdefault("questions",signature) == signature, "changed inputs or order")
    offset = 0
    for name,(panel,n) in PANELS.items():
        rows,meta = [],[]
        for i in range(n):
            pred = records[3*offset:3*offset+3]
            check(all((p["panel"],p["index"],p["layout_id"],p["route"],p["run_id"]) ==
                      (panel,i,offset,s["route"],s["run"]) and
                      (p["kq"],p["kr"],p["kextra"]) == (16,[16],0) for p in pred), "wrong replay")
            tag,x = item(pred)
            rows.append(x)
            meta.append(tag)
            offset += 1
        check(Counter(y for _,y in meta) == dict(visible=n//2,normal=n//4,invisible=n//4), "composition")
        yield name,meta,{f:np.array([row[f] for row in rows],float) for f in rows[0]}


def product_weights(anchor, select, draws=fc.DRAWS):
    """Same product multiplicities across panels. Keep each panel's own item counts."""
    products = sorted({p for p,_ in select})
    a,b = Counter(anchor), Counter(select)
    check(set(products) == {p for p,_ in anchor}, "missing product")
    reps = np.random.default_rng(fc.SEED).multinomial(len(products),np.full(len(products),1/len(products)),draws)
    w = np.vstack([np.ones(len(products)),reps])
    wa,ws = [w[:,[products.index(p) for p,_ in group]] for group in (anchor,select)]
    # Sensitivity only. Match anchor frequencies on shared product/state cells.
    common = wa * np.array([tag in b for tag in anchor])
    matched = ws * np.array([a[tag]/b[tag] for tag in select])
    check(np.all(common.sum(1)>0) and np.allclose(common.sum(1),matched.sum(1),atol=fn.TOL,rtol=0),
          "matched weights")
    return wa,ws,common,matched


def estimates(meta,x,w,matched):
    y = np.array([tag[1] for tag in meta])
    total = w.sum(1)
    v = y == "visible"
    stats = {("all","auroc"):(fit_recall.auc(x["vis_score"],v,~v,w),None,len(y))}
    for subset in ("all",*STATES):
        idx = np.ones(len(y),bool) if subset == "all" else y == subset
        n = int(idx.sum())
        sub = w[:,idx]
        check(np.all(sub.sum(1)>0), "empty state draw")
        fields = ["ce","vis_score","vis_alarm","singles"]
        if subset in ("all","visible"):
            fields += ["binary","specific"]
        if subset == "visible":
            fields += ["type_conditional","loc_conditional","type_null_minus_truth","loc_null_minus_truth",
                       "type_strict","loc_strict","joint_strict"]
        values = np.column_stack([x[f][idx] for f in fields])
        means = (sub @ values)/sub.sum(1)[:,None]
        for f,z in zip(fields,means.T,strict=True):
            stats[subset,f] = z,x[f][idx] if f in BITS else None,n
        if subset != "all":
            stats[subset,"ce_contribution"] = (sub @ x["ce"][idx])/total,None,n
        else:
            stats[subset,"matched_ce"] = ((matched @ x["ce"])/matched.sum(1),None,
                                          int(np.count_nonzero(matched[0])))
    err = np.abs(sum(stats[s,"ce_contribution"][0] for s in STATES)-stats["all","ce"][0])
    check(np.max(err) < fn.TOL, "state contributions")
    return stats


def contrast(before,after,prefix,row):
    (x,b,n),(y,c,m) = before,after
    delta = y-x
    check(n == m and np.isfinite(delta).all(), "invalid contrast")
    up = down = None
    if b is not None:
        up,down = int((c>b).sum()),int((b>c).sum())
        check(abs((up-down)/n-delta[0]) < fn.TOL, "transition accounting")
    lo,hi = fc.ci(delta[1:])
    for name,value in zip(("n","96","192","delta","lo","hi","up","down"),(n,x[0],y[0],delta[0],lo,hi,up,down)):
        row[prefix+"_"+name] = value
    return delta


def compare(arm,stats):
    for subset,f in stats["anchor",96]:
        row = dict(arch=arm[0],route=arm[1],mode=arm[2],subset=subset,metric=f)
        a,s = [contrast(stats[name,96][subset,f],stats[name,192][subset,f],name,row) for name in PANELS]
        diff = a-s
        lo,hi = fc.ci(diff[1:])
        yield dict(row,gap=diff[0],gap_lo=lo,gap_hi=hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    d = ap.parse_args().out
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and d.resolve() == d
          and d.parent == ROOT/"scores" and not d.exists(), "CPU only and fresh output")
    start = time.monotonic()
    free = disk(1<<20)
    sources_by_key,ref = sources()
    output,locks,errors = [],{},[]
    for arm in ARMS:
        stats = {}
        for t in (96,192):
            k = (*arm,t)
            src = sources_by_key[k]
            pair = {name:(meta,x) for name,meta,x in replay(src,locks)}
            wa,ws,common,matched = product_weights(pair["anchor"][0],pair["select"][0])
            for name,w,wm in (("anchor",wa,common),("select",ws,matched)):
                meta,x = pair[name]
                check(len({p for p,_ in meta}) == 24, "product count")
                line = fc.line([dict(visibility=y) for _,y in meta],x,PANELS[name][0],arm[1])
                check(line["cohort"] == ref[name][k]["cohort"], "cohort")
                errors.extend(abs(z-float(ref[name][k][f])) for f,z in line.items() if not isinstance(z,str))
                stats[name,t] = estimates(meta,x,w,wm)
                errors.append(abs(line["auroc"]-stats[name,t]["all","auroc"][0][0]))
            print(src["label"],src["run"],flush=True)
        output.extend(compare(arm,stats))
    check(np.isfinite(errors).all() and max(errors) < fn.TOL, "published metrics disagree")
    d.mkdir()
    fc.save(d,"specialist_retention",output)
    new(d/"summary.json",dict(parent=str(SOURCE),parent_sha256=LOCK,inputs=list(sources_by_key.values()),
        command=sys.orig_argv,host=socket.gethostname(),cpus=sorted(os.sched_getaffinity(0)),
        python=sys.version,numpy=np.__version__,gpu_hours=0,free_before=free,elapsed=time.monotonic()-start,
        seed=fc.SEED,draws=fc.DRAWS,locks=locks,source_sha256=digest(__file__),
        metric_checks=len(errors),max_error=max(errors),rows=len(output),
        output_sha256=digest(d/"specialist_retention.csv")))
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()

"""Read registered O5 scores together. Reconcile optional O4 visibility and decompose paired losses."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import conditional_auc as o4, control_score as cs, swap_score as o5
from .score import bootstrap, interval
from .score_io import check

EXP = Path(__file__).resolve().parents[1]
SUBSETS = dict(vis=("all","normal","invisible"), type=("all","same_loc"), loc=("all","same_type"))


def receipt(d, action):
    card = EXP/"results/runs"/(d.name+".json")
    rec = cs.read(card)
    check(rec["run_id"] == d.name and rec["action"] == action and
          rec["status"] == cs.read(d/"exit.json")["status"] == "passed" and
          rec["config_hash"] == cs.digest(d/"config.json") and
          rec["evidence"][0]["sha256"] == cs.digest(d/"evidence.json"),"unregistered or altered Run")
    return cs.read(d/"config.json"), cs.read(d/"evidence.json"), dict(
        run=d.name,label=rec["label"],card=cs.digest(card),config=rec["config_hash"],
        evidence=rec["evidence"][0]["sha256"])


def panel_lock(s, conditional):
    expected = o4.DEVS if conditional else o5.PANELS
    check(s["panel"] == dict(groups=581,names=list(expected),orders=2,shot=1),"wrong score panel")
    hashes = {f"{p}.jsonl":cs.LOCK[p] for p in (o4.PANELS if conditional else o5.DEVS)}
    if not conditional:
        hashes.update({k+".jsonl":v for k,v in o5.LOCK.items()})
    manifests = [(Path(f["path"]).name,f["sha256"]) for f in s["files"] if Path(f["path"]).name!="pred.jsonl"]
    check(len(manifests)==len(hashes) and dict(manifests)==hashes,"panel source mismatch")


def load_score(d, shared):
    c,ledger,info = receipt(d,"score")
    module = c["args"][3]
    check(module in ("lt.conditional_auc","lt.swap_score"),"not an O4 or O5 score")
    conditional = module=="lt.conditional_auc"
    d = d/"score"
    s = cs.read(d/"summary.json")
    panel_lock(s,conditional)
    manifests={Path(k).stem:v for k,v in c["manifests"].items()}
    check(manifests==({k:cs.LOCK[k] for k in o4.PANELS} if conditional else o5.LOCK)
          and len(manifests)==len(c["manifests"]), "score manifest lock")
    check(cs.digest(d/"summary.json")==ledger["score/summary.json"]["sha256"],"score summary")
    expected = {"arm.csv","views.csv","coverage.csv","paired.csv"} if conditional else {
        "arm.csv","views.csv","coverage.csv","edges.csv"}
    check(expected <= s["outputs"].keys() <= expected|{"paired.csv"},"score outputs")
    for file,sha in s["outputs"].items():
        check(sha==ledger["score/"+file]["sha256"]==cs.digest(d/file),"score output drift")
    cs.stable(shared,"tokenizer",s["tokenizer"],"tokenizer")
    check(c["parents"]==[r["run_id"] for r in s["runs"]],"evaluation parentage")
    parents, arms = [], {}
    for run in s["runs"]:
        path=d.parents[1]/run["run_id"]
        cfg,raw,ev = receipt(path,"eval")
        check(cfg["manifests"]==c["manifests"] and cfg["source_hash"]==run["source_sha256"]
              and {"config.json","layouts.jsonl.gz","pred.jsonl"} <= run["hashes"].keys()
              and all(raw[k]["sha256"]==h for k,h in run["hashes"].items()),"parent evidence")
        p = run["protocol"]
        for k in ("model_revision","dataset_revision","env_hash","precision","attention","seed","template_sha256"):
            cs.stable(shared,k,p[k],"deployment protocol")
        check(run["batches"]==[1] and cfg["init_sha256"]==p["init_sha256"] and
              cfg["ref_k"]==p["ref_k"]==[16] and cfg["k"]==p["k"] in (16,64),"cost or weight mismatch")
        for route in cfg["routes"]:
            key = cfg["adapter"] if conditional else cfg["adapter"]+"/"+route
            check(key not in arms,"duplicate parent configuration")
            arms[key]=dict(kq=cfg["k"],kr=16,route=route,weights=p["weights"],run=path.name)
        parents.append(dict(**ev,hashes=run["hashes"],protocol=p))
    seen=set()
    for a in s["arms"]:
        name=a["adapter"] if conditional else a["arm"]
        b=arms[name]
        check(name not in seen and a["greedy_conflicts"]==0 and a["weights"]==b["weights"]
              and a["route"]==b["route"] and (a["lengths"]==[16,b["kq"]] if conditional else
                  (a["kq"],a["kr"],a["run"])==(b["kq"],16,b["run"])),"arm mismatch")
        seen.add(name)
    check(seen==arms.keys() and seen and (not conditional or seen==o4.GRID.keys()),"arm coverage")
    return conditional,arms,dict(**info,summary=cs.digest(d/"summary.json"),outputs=s["outputs"],
                                 source=c["source_hash"],inputs=s["files"],parents=parents)


def identity(meta):
    return meta["weights"],meta["kq"],meta["kr"],meta["route"]


def admit(known,new):
    check(not known.keys() & new.keys(),"repeated arm")
    ids=[identity(m) for group in (known,new) for m in group.values()]
    check(len(ids)==len(set(ids)),"same deployed configuration under different names")
    known.update(new)


def index(path,*columns):
    out=defaultdict(dict)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            arm=row.get("arm",row.get("adapter"))
            key=tuple(row[k] for k in columns)
            check(key not in out[arm],"duplicate score row")
            out[arm][key]=row
    return out


def decompose(field,edges,views):
    """Only the strict comparisons form a nested sequence. Actual answers can also win ties."""
    def ok(g,order):
        v=views[field,g]
        return v["first_"+order]==v["truth"]
    def concrete(g):
        return float(views[field,g]["specific_margin"])>0
    def full(g):
        v=views[field,g]
        return concrete(g) and float(v["gap_vs_empty"])>0
    output=[]
    for e in edges:
        i,j=e["left"],e["right"]
        x,y=[(float(e[side+"_forward"])+float(e[side+"_reverse"]))/2 for side in ("left","right")]
        d=x+y
        forward,reverse=(ok(i,t) and ok(j,t) for t in ("forward","reverse"))
        actual=forward and reverse
        direction=(d>0)+.5*(d==0)
        check(d==float(e["gap"]) and direction==float(e["direction"]),"pair orientation")
        both=x>0 and y>0
        m=dict(direction=direction,both_first_forward=forward,both_first_reverse=reverse,win=d>0,tie=d==0,both_over_foil=both,
               both_first_both_orders=actual, direction_minus_actual=direction-actual,
               win_without_both=d>0 and not both, actual_without_win=actual and d<=0)
        if field!="vis":
            strict=concrete(i) and concrete(j)
            check(not strict or both,"specific winner contradicts pair margins")
            unique=full(i) and full(j)
            m.update(both_specific_unique=strict,full_unique=unique,other_class=both and not strict,
                     empty=strict and not unique,full_without_actual=unique and not actual,
                     actual_without_full=actual and not unique)
        output.append(m)
    return {k:np.asarray([r[k] for r in output],float) for k in output[0]}


def image_rates(rows,views):
    def avg(group,fn):
        return float(np.mean([fn(r["group_id"]) for r in rows if r["visibility"]==group]))
    def triple(g):
        return all(views[f,g]["both_first_correct"]=="True" for f in o5.FIELDS)
    out={"visible_six":avg("visible",triple)}
    for state in ("visible","normal","invisible"):
        out[state+"_yes"]=avg(state, lambda g:sum(views["vis",g]["first_"+o]=="Yes"
                                                   for o in ("forward","reverse"))/2)
    for field in o5.FIELDS:
        out[field+"_two"]=avg("visible",lambda g:views[field,g]["both_first_correct"]=="True")
    return out


def segments(rows):
    for f,tags in SUBSETS.items():
        pairs,groups=o5.edges(rows,f)
        for tag in tags:
            chosen=pairs[groups[tag]]
            yield f,tag,[(f,rows[i]["group_id"],rows[j]["group_id"]) for i,j in chosen]


def extract(rows,name,views,edges,arm_table):
    check(len(views)==3*len(rows),"incomplete image scores")
    for row in rows:
        for f in o5.FIELDS:
            v=views[f,row["group_id"]]
            check((v["truth"],v["visibility"],v["panel"],v["product"],v["camera"])==
                  (o5.truth(row,f),row["visibility"],row["source_panel"],row["category"],row["camera"]),
                  "wrong view or field")
            check((v["first_forward"]==v["first_reverse"]==v["truth"])==(v["both_first_correct"]=="True"),
                  "actual choice mismatch")
    tables={}
    count=0
    for f,tag,ids in segments(rows):
        part=[edges[k] for k in ids]
        if tag=="all":
            count+=len(part)
        metrics=decompose(f,part,views)
        for metric in ("direction","win","tie","both_over_foil","both_first_forward","both_first_reverse","both_first_both_orders",
                       *(("both_specific_unique",) if f!="vis" else ())):
            original=arm_table[f,tag,metric]
            check(int(original["n"])==len(part) and abs(float(original["value"])-metrics[metric].mean())<1e-12,
                  f"edge summary mismatch {name} {f} {tag} {metric}")
        tables[f,tag]=metrics
    check(len(edges)==count,"unexpected edge set")
    return tables


def profile(data,products,draws,seed):
    matrix=np.column_stack(list(data.values()))
    samples=bootstrap(matrix,products,draws,seed)
    out=dict(n=len(matrix),products=len(set(products)))
    for i,k in enumerate(data):
        out[k]=float(matrix[:,i].mean())
        if k in ("direction","both_first_both_orders","direction_minus_actual"):
            out.update({k+"_"+side:x for side,x in
                        interval(None if samples is None else samples[:,i]).items()})
    return out


def compare_vis(rows,ordinary,fixed):
    changes, invalid, gaps = 0,0,[]
    for r in rows:
        g=r["group_id"]
        u,v=ordinary[g,], fixed["vis",g]
        check((u["panel"],u["product"],u["camera"],u["support"],u["visibility"])==
              (r["source_panel"],r["category"],r["camera"],r["support_view_ids"][0],r["visibility"]),
              "O4/O5 identity")
        gaps.append(abs((float(u["yes_A"])+float(u["yes_B"]))/2-float(v["gap_vs_empty"])))
        invalid+=int(u["invalid"])
        changes+=sum(float(u["alarm_"+letter])!=(v["first_"+order]=="Yes")
                     for letter,order in (("A","forward"),("B","reverse")))
    return dict(n=len(rows),alarm_changes=changes,invalid_o4=invalid,
                margin_changes=sum(x>0 for x in gaps),max_abs=max(gaps))


def build(rows,runs,contrasts,draws,seed):
    out,shared=defaultdict(list),{}
    receipts,variants,ordinary=[],{},{}
    views,old,data={},{},{}
    for d in runs:
        conditional,arms,info=load_score(d,shared)
        receipts.append(info)
        admit(ordinary if conditional else variants,arms)
        path=d/"score"
        if conditional:
            tab=index(path/"arm.csv","panel","left","right","metric")
            old.update(index(path/"views.csv","group"))
            check(tab.keys()==old.keys()==arms.keys(),"O4 table coverage")
            for ad,t in tab.items():
                for panel in o4.DEVS:
                    for right in ("normal","invisible"):
                        item={k:t[panel,"visible",right,k]["value"] for k in
                              ("all_auc","remix_auc","cell_auc","cell_both_strict")}
                        out["conditional"].append(dict(adapter=ad,panel=panel,negative=right,**item))
            continue
        v=index(path/"views.csv","field","group")
        edges=index(path/"edges.csv","field","left","right")
        tab=index(path/"arm.csv","field","subset","metric")
        check(v.keys()==edges.keys()==tab.keys()==arms.keys(),"O5 table coverage")
        for name,meta in arms.items():
            data[name]=extract(rows,name,v[name],edges[name],tab[name])
            views[name]=v[name]
            out["images"].append(dict(arm=name,**meta,**image_rates(rows,v[name])))
    o5.validate_pairs(contrasts,variants)
    matched={identity(meta):ad for ad,meta in ordinary.items()}
    for name,meta in variants.items():
        if identity(meta) in matched:
            ad=matched[identity(meta)]
            out["replay"].append(dict(o4=ad,o5=name,**compare_vis(rows,old[ad],views[name])))
    category={r["group_id"]:r["category"] for r in rows}
    for f,tag,ids in segments(rows):
        products=[category[i] for _,i,j in ids]
        for name,m in data.items():
            out["pairs"].append(dict(field=f,subset=tag,arm=name,kq=variants[name]["kq"],
                                      **profile(m[f,tag],products,draws,seed)))
        for label,a,b in contrasts:
            diff={k:v-data[a][f,tag][k] for k,v in data[b][f,tag].items()}
            out["changes"].append(dict(field=f,subset=tag,pair=label,base=a,arm=b,
                base_kq=variants[a]["kq"],kq=variants[b]["kq"],**profile(diff,products,draws,seed)))
    return out,receipts


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,nargs="+",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--pair",nargs=3,action="append",default=[])
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    a=parser.parse_args(argv)
    root=Path(os.environ["LT_ROOT"]).resolve()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=4
          and a.bootstrap>0 and a.seed>=0,"CPU only, use up to four cores")
    dirs=[(p.parent if p.name=="score" else p).resolve() for p in a.runs]
    check(all(d.parent==root/"runs" for d in dirs) and len(set(dirs))==len(dirs),"score run paths")
    check(a.out.parent.resolve()==root/"scores" and not a.out.exists(),"expected new scores directory")
    files=[]
    _,rows=o5.panels(root/"manifests",files)
    tables,receipts=build(rows,dirs,a.pair,a.bootstrap,a.seed)
    a.out.mkdir()
    outputs={}
    for name,table in tables.items():
        path=a.out/(name+".csv")
        with path.open("x",newline="") as stream:
            w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in table for k in r)),lineterminator="\n")
            w.writeheader()
            w.writerows(table)
        outputs[path.name]=cs.digest(path)
    summary=dict(inputs=receipts,files=files,outputs=outputs,bootstrap=a.bootstrap,seed=a.seed,
                 code={k:cs.digest(EXP/"lt"/(k+".py")) for k in
                       ("swap_brief","conditional_auc","swap_score","control_score","score","score_io")},
                 command=[sys.executable,"-m","lt.swap_brief",*(sys.argv[1:] if argv is None else argv)])
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(a.out,cs.digest(a.out/"summary.json"))


if __name__=="__main__":
    main()

"""Pair a visibility decision with the model's literal type and location answers. CPU only."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from . import control_score as cs, field_order as fo
from .control_score import digest, read, stable
from .score_io import check, FIELDS, NONE

EXP=Path(__file__).resolve().parents[1]
DEVS=("dev1","dev2")
DEV={n+s for n in DEVS for s in ("","_rev")}
CAL={"cal","cal_rev"}


def collect(root,dirs):
    files,runs=[],[]
    panels=cs.load_panels(root/"manifests",DEV|CAL,1,files)
    rows=sum((panels[d] for d in DEVS),[])
    cal=panels["cal"]
    check(len(rows)==384 and len(cal)==480 and
          all(len({r[k] for r in rows+cal})==864 for k in ("group_id","view_id","image_sha256")),
          "mixed calibration or panels")
    for name in DEVS:
        fo.validate_menus(panels[name],panels[name+"_rev"])
    check(digest(fo.TOKENIZER)==read(root/"provenance/model.json")["files"][str(fo.TOKENIZER)][0],
          "tokenizer drift")
    tok=Tokenizer.from_file(str(fo.TOKENIZER))
    locks=defaultdict(dict)
    vis=defaultdict(lambda:defaultdict(dict))
    pred=defaultdict(dict)
    for d in dirs:
        reg=read(EXP/"results/runs"/(d.name+".json"))
        check(d.resolve()==(root/"runs"/d.name).resolve() and reg["status"]=="passed"
              and reg["config_hash"]==digest(d/"config.json")
              and reg["evidence"][0]["sha256"]==digest(d/"evidence.json"),"registration or evidence")
        c=read(d/"config.json")
        names=[Path(f).stem for f in c["manifests"]]
        check(set(names)==set(c["panels"]) and
              ((set(names)<=CAL and c["fields"]==["vis"]) or
               (set(names)<=DEV and tuple(c["fields"]) in (FIELDS[:3],FIELDS))) and
              c["micro_eval"]==1 and c["deterministic"] and c["require_cache"] and c["ref_k"]==[16]
              and c["side"]==448 and c["taps"]==[16] and (c["start"],c["stop"],c["stride"])==(0,None,1)
              and c["k"] in (16,64,70) and not c.get("route_k"),"expected one matched B1 family")
        check(reg["working_tree_hash"]==c["source_hash"] and reg["label"]==c["label"] and
              reg["parent_run_ids"]==c["parents"],"source or parents")
        selected={c["adapter"]+"/"+s for s in c["routes"]}
        info=cs.run_predictions(d,panels,1,selected,locks,vis,files)
        check(reg["acceptance"]["weights"]==info["protocol"]["weights"] and info["batches"]==[1],
              "weights or batch")
        info["hashes"]["evidence.json"]=digest(d/"evidence.json")
        runs.append(info)
        src=Path(c["source_dir"])
        hashes=read(src/"sha256.json")
        modules=["worker","host","learn","routes"]
        if c.get("mass_base"):
            modules+=["mass"]
        if c.get("w2"):
            modules+=["reliability_gate","spatial_readout","quadrant_signal","spatial_reliability"]
        if any(s.startswith(("action_","rest_")) for s in c["routes"]):
            modules+=["routes_remainder","routes_action"]
        if c.get("feature"):
            modules+=["evidence"]
        for op in modules:
            name=f"lt/{op}.py"
            check(digest(src/name)==hashes[name],"operator snapshot")
            for arm in selected:
                stable(locks["code"],(arm,op),hashes[name],"matched calibration code")
        for arm in selected:
            stable(locks["operation"],arm,{k:c.get(k) for k in
                   ("mass_base","w2","readout","action_sha256","control","feature","key_access")},
                   "calibration operator")
        for k in ("model_revision","dataset_revision","precision","attention","template_sha256","env_hash"):
            stable(locks["common"],k,info["protocol"][k],"model family")
        with gzip.open(d/"layouts.jsonl.gz") as trace,(d/"pred.jsonl").open("rb") as stream:
            for row in (r for name in names for r in panels[name]):
                for route in c["routes"]:
                    arm=c["adapter"]+"/"+route
                    t=json.loads(next(trace))
                    ref,q=t["slots"]
                    if c.get("mass_base"):
                        base,mode=route.split("__")
                        expected=None if mode=="native" else dict(policy=mode,reference=1.,
                            query=[1. if mode=="zero" else 4.]*c["k"],
                            scope={"inner4":"inner","tail4":"tail"}.get(mode,"all"))
                        check(base==c["mass_base"]==q["meta"]["name"] and mode in
                              ("native","zero","tail4","inner4","q4") and
                              q["meta"].get("multiplicity")==expected,"gain policy")
                    if c.get("w2"):
                        gate=q["meta"]["w2"]
                        mode=c["w2"]["mode"]
                        desired=1. if mode=="unit" else gate["angle" if mode=="angle" else "gap"]
                        check(gate["applied"]==gate["own"]==desired and gate["donor"] is None
                              and q["meta"]["quadrant_signal"]==c["readout"],"W2 inference rule")
                    stable(locks["ref"],row["support_view_ids"][0],ref,"shared support")
                    stable(locks["query"],(c["k"],route.split("__")[0],row["view_id"]),
                           [q[k] for k in ("idx","sources","feature_sha256")],"raw features")
                    for field,pos in zip(c["fields"],t["positions"],strict=True):
                        p=json.loads(next(stream))
                        item=row["questions"][field]
                        qid=item["question_id"]
                        check(p["question_id"]==qid and qid not in pred[arm] and p["layout_id"]==t["id"]
                              and p["adapter"]+"/"+p["route"]==arm and
                              tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"] and
                              fo.positions(fo.tokens(tok,item["prompt"],1),t["slots"],16)==(pos,p["length"]),
                              "question, order, first symbol or position")
                        pred[arm][qid]=p
            check(not trace.read() and not stream.read(),"trailing records")
    check(all(set(v)==DEV|CAL for v in vis.values()),"each arm needs both orders on all three cohorts")
    return panels,vis,pred,dict(files=files,runs=runs,tokenizer=digest(fo.TOKENIZER),
                                weights=locks["weights"],operators=locks["operation"],budgets=locks["budget"])


def literal(row,records):
    """Ungated, one actual answer per field. The strict concrete diagnostic never changes a prediction."""
    out={}
    for field in FIELDS[:3]:
        q=row["questions"][field]
        p=records[q["question_id"]]
        answer=q["option_ids"].get(p["pred"])
        out[field]=answer==q["semantic_answer"]
        if field=="vis":
            out["alarm"]=answer=="Yes"
        else:
            out[field+"_specific"]=answer not in (None,NONE)
            if row["visibility"]=="visible":
                z=dict(zip(p["option_order"],p["logits"],strict=True))
                z.pop(NONE)
                out[field+"_unique"]=z.pop(q["semantic_answer"])>max(z.values())
    if row["visibility"]!="visible":
        return {k:out[k] for k in ("alarm","loc_specific","type_specific")}
    return dict(alarm=out["alarm"],loc=out["loc"],type=out["type"],
                attrs=out["loc"] and out["type"],three=out["vis"] and out["loc"] and out["type"],
                unique_attrs=out["loc_unique"] and out["type_unique"])


def align(panels,vids,records):
    def orders(name):
        return cs.aligned(panels[name],panels[name+"_rev"],vids[name],vids[name+"_rev"])
    cal=orders("cal")
    dev=[]
    for name in DEVS:
        rev={r["view_id"]:r for r in panels[name+"_rev"]}
        for row,r in zip(panels[name],orders(name),strict=True):
            a,b=literal(row,records),literal(rev[row["view_id"]],records)
            both={k+"_both":a[k] and b[k] for k in a if k!="alarm"}
            dev.append(dict(**r,panel=name,original_items={**a,**both},reverse_items={**b,**both}))
    checks=list(cs.threshold_table(dev,cal,0,0))
    return dev,cal,{(x["mode"],x["target"]):x for x in checks}


def cuts(values,weights,pct):
    """Strict quantile plus *diagnostic-only* fraction between adjacent whole-score decisions."""
    check(pct in (5,10) and np.isfinite(values).all() and np.all(weights.sum(1)>0),"empty normal support")
    order=np.argsort(-values)
    goal=weights.sum(1)*pct/100
    ix=(weights[:,order].cumsum(1)>goal[:,None]).argmax(1)
    bound=values[order[ix]]
    above=(weights*(values>bound[:,None])).sum(1)
    ties=(weights*(values==bound[:,None])).sum(1)
    fraction=(goal-above)/ties
    check(np.all((fraction>=0)&(fraction<1)),"bad interpolation")
    return bound,fraction


def plans(dev,cal,checkpoints,dw,cw,thresholds,info):
    """Replicate 0 is the point estimate. Product multiplicities are shared across arms and stages."""
    for mode in cs.ORDERS:
        score=np.array([r[mode+"_margin"] for r in dev])
        normal=np.array([r["visibility"]=="normal" for r in dev])
        base=np.array([r[mode+"_margin"] for r in cal])
        if mode!="mean":
            yield mode,"raw",None
        yield mode,"zero",(score>0)[None,:]
        for pct in (5,10):
            target=str(pct)+"%"
            cut,_=cuts(base,cw,pct)
            ref=checkpoints[mode,target]
            check(cut[0]==ref["threshold"] and (base>cut[0]).sum()==ref["cal_alarms"],"control drift")
            gate=score>cut[:,None]
            thresholds.append(dict(**info,mode=mode,target=target,threshold=cut[0],
                cal_n=len(base),cal_alarm=ref["cal_alarms"],cal_ties=int((base==cut[0]).sum()),
                dev_normal_n=int(normal.sum()),dev_normal_alarm=int(gate[0,normal].sum()),
                dev_normal_ties=int((score[normal]==cut[0]).sum())))
            yield mode,target,gate
            if mode=="mean":
                b,f=cuts(score[normal],dw[:,normal],pct)
                mix=(score>b[:,None])+f[:,None]*(score==b[:,None])
                check(np.allclose((dw[:,normal]*mix[:,normal]).sum(1),dw[:,normal].sum(1)*pct/100),
                      "diagnostic false alarm budget")
                yield mode,"dev_roc_"+target,mix


def evaluate(dev,cal,checkpoints,dw,cw,thresholds,info):
    for mode,target,gate in plans(dev,cal,checkpoints,dw,cw,thresholds,info):
        attr="reverse_items" if mode=="reverse" else "original_items"
        for subset,rows in cs.subset_rows(dev):
            if subset=="all":
                continue
            mask=np.array([r["tiny"] if subset=="tiny" else r["visibility"]==subset for r in dev])
            names=list(rows[0][attr])
            x=np.array([[r[attr][k] for k in names] for r in rows],float)
            weights=dw[:,mask]
            denom=weights.sum(1)
            if gate is not None:
                x[:,names.index("alarm")]=1.
                weights=weights*gate[:,mask]
            point=x if gate is None else x*gate[0,mask,None]
            with np.errstate(invalid="ignore"):
                means=(weights@x)/denom[:,None]
            for j,k in enumerate(names):
                yield (mode,target,subset,k),point[:,j],means[:,j]


def interval(x):
    x=x[1:][np.isfinite(x[1:])]
    lo,hi=np.percentile(x,[2.5,97.5]) if len(x) else (None,None)
    return dict(lo=lo,hi=hi,reps=len(x))


def analyze(panels,data,pairs,draws,seed):
    check(len({k for k,_,_ in pairs})==len(pairs) and
          all(a in data and b in data and a!=b for _,a,b in pairs),"invalid comparison")
    rows=sum((panels[d] for d in DEVS),[])
    membership=[d for d in DEVS for _ in panels[d]]
    labels=sorted({r["category"] for r in rows})
    idx={x:i for i,x in enumerate(labels)}
    count=len(labels)
    samples=np.random.default_rng(seed).multinomial(count,np.full(count,1/count),draws)
    weights=np.vstack([np.ones(count,dtype=int),samples])
    cw=weights[:,[idx[r["category"]] for r in panels["cal"]]]
    check(count==24 and np.all(cw.sum(1)==480),"calibration product coverage")
    tables=dict(thresholds=[],arm=[],paired=[],roc=[])
    for panel in (*DEVS,"pooled"):
        keep=[i for i,d in enumerate(membership) if panel in (d,"pooled")]
        dw=weights[:,[idx[rows[i]["category"]] for i in keep]]
        scores={}
        for arm,(dev,cal,ref) in data.items():
            choice=[dev[i] for i in keep]
            info=dict(panel=panel,arm=arm)
            scores[arm]={}
            for key,point,reps in evaluate(choice,cal,ref,dw,cw,tables["thresholds"],info):
                mode,target,subset,metric=key
                item=dict(**info,mode=mode,target=target,subset=subset,metric=metric,
                          n=len(point),count=point.sum(),value=reps[0],**interval(reps))
                diagnostic=target.startswith("dev_roc_")
                if diagnostic:
                    tables["roc"].append(dict(**item,comparison="",left="",right=""))
                else:
                    tables["arm"].append(item)
                scores[arm][key]=point,reps
        for name,a,b in pairs:
            check(scores[a].keys()==scores[b].keys(),"missing comparison terms")
            for key,(x,u) in scores[a].items():
                y,v=scores[b][key]
                mode,target,subset,metric=key
                delta=v-u
                common=dict(panel=panel,mode=mode,target=target,subset=subset,metric=metric,
                            comparison=name,left=a,right=b,n=len(x),**interval(delta))
                if target.startswith("dev_roc_"):
                    tables["roc"].append(dict(**common,arm="",count=(y-x).sum(),value=delta[0]))
                else:
                    alarm=(mode,target,subset,"alarm")
                    ga,gb=scores[a][alarm][0],scores[b][alarm][0]
                    shifts={}
                    for baseline in ("raw","zero"):
                        refmode="original" if mode=="mean" and baseline=="raw" else mode
                        prefix="minus_"+baseline
                        if target in ("5%","10%"):
                            refkey=refmode,baseline,subset,metric
                            change=delta-(scores[b][refkey][1]-scores[a][refkey][1])
                            ci=interval(change)
                            shifts.update({prefix:change[0],prefix+"_lo":ci["lo"],prefix+"_hi":ci["hi"]})
                        else:
                            shifts.update({prefix:None,prefix+"_lo":None,prefix+"_hi":None})
                    tables["paired"].append(dict(**common,**shifts,before=u[0],after=v[0],delta=delta[0],
                        up=int((y>x).sum()),down=int((y<x).sum()),
                        new_alarm_up=None if target=="raw" else int(((y>x)&(gb>ga)).sum()),
                        removed_alarm_down=None if target=="raw" else int(((y<x)&(gb<ga)).sum())))
    return tables


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",type=Path,nargs="+",required=True)
    cli.add_argument("--pair",nargs=3,action="append",required=True,metavar=("NAME","LEFT","RIGHT"))
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    args=cli.parse_args()
    root=Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and args.bootstrap>0 and args.seed>=0 and
          args.out.resolve().parent==(root/"scores").resolve() and not args.out.exists(),"CPU and new directory")
    panels,vis,pred,meta=collect(root,args.runs)
    data={a:align(panels,v,pred[a]) for a,v in vis.items()}
    tables=analyze(panels,data,args.pair,args.bootstrap,args.seed)
    args.out.mkdir()
    outputs={}
    for name,table in tables.items():
        path=args.out/(name+".csv")
        with path.open("x",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(table)
        outputs[path.name]=digest(path)
    modules=("alarm_decision","control_score","field_order","score","score_compare","score_io")
    meta.update(outputs=outputs,source={m:digest(EXP/"lt"/(m+".py")) for m in modules},
                groups=384,cal=480,cluster="category",pairs=args.pair,command=sys.argv,
                bootstrap=args.bootstrap,seed=args.seed)
    with (args.out/"summary.json").open("x") as f:
        json.dump(meta,f,allow_nan=False,indent=2)
    print(args.out,digest(args.out/"summary.json"))


if __name__=="__main__":
    main()

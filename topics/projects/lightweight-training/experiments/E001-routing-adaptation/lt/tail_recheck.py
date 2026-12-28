"""A14. Release four fixed suffixes, or audit all twelve paired endpoints on CPU."""
import argparse
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from . import fit_choice as fc, fit_probe as fp, fit_read as fr, rate_grid as rg, rate_probe as rp
from . import schedule_choice as sched, seed_choice as sc, seed_probe as sp, tail_probe as tp
from . import tail_seeds as ts
from .exposure_audit import expect, read
from .locks import ROOT, digest
from .records import EXP, REGISTER, labels, new
from .schedule_train import identical
from .score_io import check
from .seed_training import SEEDS, owner
from .tail_probe import PANEL

NETS = ("m512","t320")
ARMS = ("constant","tail_cosine")
CELLS = [(a,m,s) for s in SEEDS for a in NETS for m in ARMS]
FILES9 = {"sources.csv","metrics.csv","comparisons.csv","endpoints.csv","strata.csv","transfer.csv"}


def argument(report,flag):
    cmd = report["command"]
    check(cmd.count(flag)==1, "missing or repeated "+flag)
    return Path(cmd[cmd.index(flag)+1])


def index(path,keys):
    table = sc.table(path)
    by_key = {tuple(row[k] for k in keys):row for row in table}
    check(len(table)==len(by_key)>0, "missing or duplicate "+path.name)
    return by_key


def accepted(path,study,training=None):
    """Use only the completed recheck tables. Their choices bind the exact training files."""
    if study=="A8":
        report = tp.a8_acceptance(path)
        metric_keys = ("arch","mode","step")
    else:
        check(study=="A9" and training, "A9 training receipt required")
        report = tp.summary(path,FILES9)
        expect(report,stage="recheck",version=sp.VERSION,modules=sc.modules(),draws=fc.DRAWS,
               seed=fc.SEED,training=training["a9_sha256"])
        metric_keys = ("arch","mode","step","seed")
    choice = argument(report,"--recheck")
    a6 = sc.directory(argument(report,"--a6"))
    sc.directory(choice.parent)
    check(choice.resolve()==choice and digest(choice)==report["choice"] and
          argument(report,"--out")==path and digest(a6/"choices.json")==report["a6"],
          study+" recheck lineage")
    sc.locked_a6(a6)
    if study=="A8":
        receipt = sched.audit_receipt(choice,a6)
    else:
        receipt = sc.audit_receipt(choice)
        expect(receipt, training=training["a9"], training_hash=report["training"], a6=str(a6))
        old = sc.directory(argument(report,"--a6-recheck"))
        check(digest(old/"summary.json")==report["a6_recheck"] and
              rg.frozen(old,"recheck")["choice"]==report["a6"], "A9 historical recheck")
    refs = {tuple(row[:-1]):row[-1] for row in receipt["selected_weights"]}
    check(len(refs)==len(receipt["selected_weights"])==len(receipt["required"])
          and set(refs)=={tuple(k) for k in receipt["required"]},study+" selected files")
    sources = index(path/"sources.csv",("label",))
    metrics = index(path/"metrics.csv",metric_keys)
    check(set(metrics)=={tuple(map(str,k)) for k in refs} and len(sources)==len(refs),
          study+" accepted endpoint coverage")
    return dict(a6=a6,choice=choice,hash=report["choice"],refs=refs,sources=sources,metrics=metrics)


def replayed(old,meta,key,stats):
    def match(row,actual):
        return row=={k:("" if v is None else str(v)) for k,v in actual.items()}
    check(old["refs"][key]==meta["checkpoint_sha256"] and
          match(old["sources"][meta["label"],],meta) and
          match(old["metrics"][tuple(map(str,key))],stats), "historical source, weight or metric drift")


def provenance(meta,point,study,s,mode):
    d = ts.run_dir(meta["run"])
    c,files = fr.receipt(d,"eval")
    check(c["manifests"]==rp.expected("recheck") and c["env_hash"]==ts.ft.ENV
          and c["panels"]==[PANEL] and c["seed"]==s and c["fit_step"]==384
          and c["fit_stage"]=="recheck" and point["run"] in c["parents"]
          and c["fit_owner"]==point["label"], "evaluation parent or panel")
    init = ts.run_dir(point["run"])/"step-00384.pt"
    check(Path(c["init"])==init==init.resolve() and
          (meta["parent"],meta["checkpoint_sha256"],meta["weights"])==
          (point["run"],point["file"],point["model"]) and
          fr.weight(init,point["label"],meta["arch"],384)==(point["model"],point["file"]),
          "checkpoint mismatch")
    reg = REGISTER/(d.name+".json")
    rec,exit_info,result = read(reg),read(d/"exit.json"),read(d/"result.json")
    req = read(d/"request.json")
    expect(rec,label=c["label"],run_id=d.name,working_tree_hash=c["source_hash"],git_commit=c["commit"],
           snapshot_uri=c["source_dir"],environment=c["env_hash"],command=req["command"],
           parent_run_ids=c["parents"],gpu_hours=exit_info["gpu_hours"])
    expect(rec["hardware"],host="gpu41",uuid=req["state"]["uuid"],device="NVIDIA GeForce RTX 3090")
    expect(result,counts={PANEL:fp.SIZE},processed=fp.SIZE,predictions=3*fp.SIZE,cache_hits=2*fp.SIZE,
           cache_writes=0,checkpoint=384,weights=point["model"])
    check(0<result["wall_s"]<exit_info["seconds"]<1740 and
          math.isclose(rec["gpu_hours"]*3600,exit_info["seconds"]) and
          0<result["peak_bytes"]<=result["peak_reserved"], "evaluation cost")
    return dict(meta,study=study,seed=s,schedule=mode,reused=int(study!="A14"),register=digest(reg),
                train_label=point["label"],train_evidence=digest(init.parent/"evidence.json"),
                artifact=str(d),commit=c["commit"],source_dir=c["source_dir"],
                predictions_sha256=files["pred.jsonl"]["sha256"],
                layouts_sha256=files["layouts.jsonl.gz"]["sha256"],uuid=rec["hardware"]["uuid"],
                gpu_hours=rec["gpu_hours"],gpu_s=exit_info["seconds"],worker_s=result["wall_s"],
                peak_bytes=result["peak_bytes"],peak_reserved=result["peak_reserved"],
                predictions=result["predictions"],cache_hits=result["cache_hits"])


def collect(rows,training,a8,a9):
    """Start with A6 layouts from A8's constant arm, then require agreement on every view."""
    check(a8["a6"]==a9["a6"], "different A6 origin")
    controls = sc.training(Path(training["a9"]))
    names = [tp.plan("recheck",a,"tail_cosine",384,s)["label"] for a,s in tp.CELLS]
    runs = dict(zip(names,labels(*names),strict=True))
    # Reuse A9's CE, native first-symbol, layout and order checks unchanged.
    reader = ts.private(sc)
    reader.sp = tp
    locks,data,sources = {},{},[]
    for a,m,s in CELLS:
        if s==42:
            study = "A8"
            key = sched.resolve(a,m,384)
            physical = key[1]
            constant = m=="constant"
            name = (fp.plan("recheck",a,"original",384) if constant else rp.plan("recheck",*key))["label"]
            d = ts.run_dir(a8["sources"][name,]["run"])
            if constant:
                arrays,meta = fr.parse(d,"recheck",a,"original",384,locks,a8["a6"]/"choices.json")
                ref = controls[a,"original",384,s]
                point = dict(label=owner(a,"original",s),run=ref["run"],file=ref["file"],model=ref["weights"])
            else:
                arrays,meta = rg.new_run(d,"recheck",*key,locks,a8["choice"])
                parent,h = ts.A8[a]
                check(digest(ts.run_dir(parent)/"evidence.json")==h, "A8 training evidence")
                point = dict(label="A8-tail_cosine-"+a,run=parent,file=a8["refs"][key],
                             model=read(ts.run_dir(parent)/"result.json")["model_hash"])
            original = dict(meta,mode=physical,reused=int(constant))
            row = dict(arch=a,mode=physical,step=384,**fc.line(rows,arrays[PANEL],PANEL,"all"))
            replayed(a8,original,key,row)
        else:
            p = tp.plan("recheck",a,"tail_cosine",384,s)
            r = training["reports"][p["fit_owner"]]
            if m=="constant":
                study = "A9"
                key = a,"original",384,s
                point = r["control"]
                ref = controls[key]
                check(point==dict(label=owner(a,"original",s),run=ref["run"],file=ref["file"],
                                  model=ref["weights"]), "A9 original mismatch")
                name = sp.plan("recheck",*key)["label"]
                d = ts.run_dir(a9["sources"][name,]["run"])
                arrays,meta = sc.new_run(d,"recheck",key,locks,a9["choice"],ref)
                original = dict(meta,seed=s,mode="original",reused=0,gpu_hours=read(d/"exit.json")["gpu_hours"])
                row = dict(arch=a,mode="original",step=384,seed=s,**fc.line(rows,arrays[PANEL],PANEL,"all"))
                replayed(a9,original,key,row)
            else:
                study = "A14"
                point = r["saved"]["384"]
                arrays,meta = reader.new_run(runs[p["label"]],"recheck",(a,m,384,s),locks,None,
                                             dict(point,weights=point["model"]))
        check(set(arrays)=={PANEL}, "unexpected recheck panel")
        data[a,m,s] = arrays[PANEL]
        sources.append(provenance(meta,point,study,s,m))
        print(meta["label"],meta["run"],"verified",flush=True)
    check(all(len({r[k] for r in sources})==12 for k in ("run","parent","weights","checkpoint_sha256")),
          "duplicate endpoint")
    return data,sources,fr.sha([locks[row["view_id"]] for row in rows])


# All rates are fractions. "singles" is all three native first symbols correct.
MENU = ("ce","vis_ce","type_ce","loc_ce","menu_hit","vis_menu_hit","type_menu_hit","loc_menu_hit",
        "brier","confidence")
NATIVE = ("hit","vis_hit","type_hit","loc_hit","invalid","vis_invalid","type_invalid","loc_invalid",
          "vis_alarm","singles")
BINARY = set(NATIVE)-{"hit","invalid"}
SUBSETS = ("all","visible","normal","invisible","negative")


def paired(data,rows,weights):
    """Resample products jointly, preserving one observation per object across all twelve arms."""
    check(set(data)==set(CELLS) and weights.ndim==2 and weights.shape[1]==len(rows)
          and np.isfinite(weights).all() and (weights>=0).all() and np.allclose(weights.sum(1),1),
          "paired panel or draws")
    states = np.array([r["visibility"] for r in rows])
    check(set(states)=={"visible","normal","invisible"}, "visibility coverage")
    endpoints,pairs = [],[]
    for subset in SUBSETS:
        keep = states==subset
        if subset=="all":
            keep = np.ones(len(rows),bool)
        elif subset=="negative":
            keep = states!="visible"
        w = weights[:,keep]
        check((w.sum(1)>0).all(), "empty product draw")
        w = w/w.sum(1,keepdims=True)

        def stats(values,metric):
            # Explicitly average the seed-specific outcomes on each object first.
            matched = np.vstack((values,values.mean(axis=0)))
            means = matched.mean(axis=1)
            boot = matched@w.T
            for i,seed in enumerate((*SEEDS,"mean")):
                lo,hi = fc.ci(boot[i])
                yield dict(metric=metric,readout="menu" if metric in MENU else "native",subset=subset,
                           n=int(keep.sum()),draws=len(w),seed=seed,value=float(means[i]),
                           lo=lo,hi=hi,seed_min=float(means[:-1].min()),seed_max=float(means[:-1].max()))

        for field in (*MENU,*NATIVE):
            gaps = {}
            for a in NETS:
                arms = []
                for m in ARMS:
                    y = np.stack([data[a,m,s][field] for s in SEEDS]).astype(float)
                    check(y.shape==(len(SEEDS),len(rows)) and np.isfinite(y).all() and
                          (y>=0).all() and (field not in BINARY or np.isin(y,[0.,1.]).all()),
                          "invalid metric "+field)
                    values = y[:,keep]
                    arms.append(values)
                    endpoints.extend(dict(arch=a,schedule=m,step=384,**r) for r in stats(values,field))
                gaps[a] = arms[1]-arms[0]
                pairs.extend(contrast(a,*arms,stats,field))
            pairs.extend(contrast("interaction",gaps["m512"],gaps["t320"],stats,field))
    return endpoints,pairs


def contrast(arch,before,after,stats,field):
    interaction = arch=="interaction"
    delta = after-before
    for j,entry in enumerate(stats(delta,field)):
        average = entry["seed"]=="mean"
        up = down = None
        if not interaction and field in BINARY:
            # Count within seed before taking a mean. Opposite flips must not cancel.
            gains,losses = (delta>0).sum(1),(delta<0).sum(1)
            up = float(gains.mean()) if average else int(gains[j])
            down = float(losses.mean()) if average else int(losses[j])
        yield dict(arch=arch,contrast="t320_minus_m512_gap" if interaction else "tail_cosine_minus_constant",
                   before=float((before if average else before[j]).mean()),
                   after=float((after if average else after[j]).mean()),
                   delta=entry.pop("value"),up=up,down=down,**entry)


def tradeoffs(pairs):
    index = {(r["arch"],r["seed"],r["metric"],r["subset"]):r for r in pairs}
    out = []
    for a in NETS:
        for seed in (*SEEDS,"mean"):
            def diff(metric,state):
                return index[a,seed,metric,state]["delta"]
            ce = diff("ce","all")
            rec = diff("vis_alarm","visible")
            both = diff("ce","visible")<0 and diff("ce","negative")<0
            out.append(dict(arch=a,seed=seed,ce=ce,recall=rec,normal_fp=diff("vis_alarm","normal"),
                            invisible_fp=diff("vis_alarm","invisible"),
                            ce_down_recall_down=int(ce<0 and rec<0),positive_negative_ce_down=int(both),
                            **{state+"_ce":diff("ce",state) for state in SUBSETS[1:]}))
    return out


def costs(sources,training):
    hours = {k:math.fsum(x["gpu_hours"] for x in sources if x["study"]==k) for k in ("A8","A9","A14")}
    added = math.fsum(r["costs"]["gpu_hours"] for r in training["reports"].values())
    check(math.isclose(added,training["gpu_hours"]), "suffix cost total")
    return dict(reused_recheck_gpu_hours=hours["A8"]+hours["A9"],added_recheck_gpu_hours=hours["A14"],
                added_training_gpu_hours=added,added_gpu_hours=added+hours["A14"],
                peak_eval_bytes=max(x["peak_bytes"] for x in sources))


def score(args,spec,training,start):
    a8 = accepted(args.a8_recheck,"A8")
    a9 = accepted(args.a9_recheck,"A9",training)
    rows,w = sc.cohort("recheck")
    data,sources,trace = collect(rows,training,a8,a9)
    endpoints,pairs = paired(data,rows,w)
    metrics = [dict(arch=a,schedule=m,seed=s,step=384,**fc.line(rows,data[a,m,s],PANEL,"all"))
               for a,m,s in CELLS]
    with TemporaryDirectory(dir=ROOT/"tmp") as tmp:
        d = Path(tmp)/"tables"
        d.mkdir()
        for name,table in (("metrics",metrics),("sources",sources),("endpoints",endpoints),
                           ("comparisons",pairs),("tradeoffs",tradeoffs(pairs))):
            fc.save(d,name,table)
        new(d/"summary.json",dict(stage="recheck",version=tp.VERSION,command=sys.orig_argv,
            preregistration=tp.PLAN,config=digest(EXP/tp.SPEC),release=spec["common"],
            a9_recheck=str(args.a9_recheck),a9_sha256=digest(args.a9_recheck/"summary.json"),
            a9_training=training["a9_sha256"],a8_choice=a8["hash"],a9_choice=a9["hash"],
            a6_selection=sc.A6_SHA,model=ts.ft.HOST,env=ts.ft.ENV,
            manifests=rp.expected("recheck"),input_trace=trace,objects=len(rows),products=24,
            query_tokens=64,reference_tokens=16,step=384,seeds=SEEDS,draws=fc.DRAWS,seed=fc.SEED,
            cost=costs(sources,training),python=sys.version,numpy=np.__version__,
            modules={**sc.modules(),**tp.modules((*tp.A8_MODULES,"tail_probe","tail_recheck","tail_seeds"))},
            elapsed_s=time.monotonic()-start,cpu_s=time.process_time(),
            outputs={p.name:digest(p) for p in d.iterdir()}))
        check(not args.out.exists(), "fresh output")
        d.rename(args.out)
    print(args.out,digest(args.out/"summary.json"))


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write-configs",action="store_true")
    action.add_argument("--out",type=Path)
    parser.add_argument("--training",type=Path,default=ROOT/"scores/a14-training")
    parser.add_argument("--a8-recheck",type=Path,default=ROOT/"scores/a8-recheck")
    parser.add_argument("--a9-recheck",type=Path)
    args = parser.parse_args()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="","CPU only")
    path = EXP/tp.SPEC
    if args.write_configs:
        check(not path.exists() and args.a9_recheck is None, "new A14 config and no A9 recheck input")
        spec,_ = tp.grid(args.training,args.a8_recheck)
        new(path,spec)
        print(path,digest(path))
    else:
        check(not sc.directory(args.out).exists(), "fresh score directory")
        args.a9_recheck = args.a9_recheck or ROOT/"scores/a9-recheck"
        spec,training = tp.grid(args.training,args.a8_recheck)
        check(identical(read(path),spec), "A14 configuration drift")
        score(args,spec,training,start)


if __name__=="__main__":
    main()

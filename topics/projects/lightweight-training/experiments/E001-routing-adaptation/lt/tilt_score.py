"""DScale10. Freeze four rechecks or score them against the original DScale3-new controls."""
import argparse
import math
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from . import fit_choice as fc, fit_read as fr, product_direction as pd, scale_choice as sc
from . import scale_ranking as sr, tilt_probe as tp, view_choice
from .exposure_audit import expect, read
from .large_choice import auc_draws
from .locks import REAL, REVISION, ROOT, digest, disk
from .records import EXP, REGISTER, new, stamp
from .schedule_train import identical
from .score_io import check
from .tilt_probe import PANEL, STEP

ARMS = (*tp.MODES, "new")
PAIRS = (tp.MODES, ("soften","new"), ("sharpen","new"))
KEYS = [(a,m,STEP) for a in sc.NETS for m in ARMS]


def history(tmp):
    # Recreate both historical tables byte for byte before retaining just two endpoints.
    data,sources,rows = sr.prior.verified(sr.CHOICE,sr.RECHECK,sr.SHA)
    fc.save(tmp,"sources",sources)
    fc.save(tmp,"metrics",[dict(arch=a,mode=m,step=t,**fc.line(rows,v,PANEL,"all"))
                          for (a,m,t),v in data.items()])
    for name in ("sources.csv","metrics.csv"):
        check(digest(tmp/name) == digest(sr.RECHECK/name), "DScale3 replay "+name)
    # Recover the A6 per-view locks used by scale_prior.verified for the new reads.
    locks = {}
    anchor, = (r for r in sources if (r["arch"],r["mode"],r["step"]) == ("m512",sc.BASE,384))
    choice = Path(read(sr.CHOICE)["a6"])/"choices.json"
    _,meta = fr.parse(tp.ts.run_dir(anchor["run"]),"recheck","m512",sc.BASE,384,locks,choice)
    expect(anchor,**meta)
    controls = [r for r in sources if r["mode"] == "new" and r["step"] == STEP]
    check(len(controls) == 2 and {r["arch"] for r in controls} == set(sc.NETS), "DScale3 controls")
    for r in controls:
        sc.source(read(tp.ts.run_dir(r["run"])/"config.json"),locks)
    return rows,locks,{(a,"new",STEP):data[a,"new",STEP] for a in sc.NETS},controls


def evidence(meta):
    d = tp.ts.run_dir(meta["run"])
    c,files = fr.receipt(d,"eval")
    reg = REGISTER/(d.name+".json")
    rec,req,end,r = map(read,(reg,d/"request.json",d/"exit.json",d/"result.json"))
    owner = c["fit_owner"]
    init = tp.ts.run_dir(meta["parent"])/f"step-{STEP:05d}.pt"
    check(init.resolve() == init == Path(c["init"]) and init.parent.name in c["parents"]
          and c["manifests"] == tp.HOST["manifests"] and c["env_hash"] == tp.ts.ft.ENV
          and fr.weight(init,owner,meta["arch"],STEP) == (meta["weights"],meta["checkpoint_sha256"]),
          "DScale10 archived weights or panel")
    expect(rec,run_id=d.name,label=meta["label"],parent_run_ids=c["parents"],git_commit=c["commit"],
           experiment_id="E001",model_revision=REVISION,dataset_revision=REAL,
           snapshot_uri=c["source_dir"],working_tree_hash=c["source_hash"],environment=c["env_hash"],
           command=req["command"],split=[PANEL],gpu_hours=end["gpu_hours"])
    expect(rec["hardware"],host="gpu41",uuid=req["state"]["uuid"],device="NVIDIA GeForce RTX 3090")
    expect(r,counts={PANEL:576},predictions=1728,cache_hits=1152,cache_writes=0,
           checkpoint=STEP,weights=meta["weights"])
    check(0 < r["wall_s"] < end["seconds"] < 1740 and math.isclose(rec["gpu_hours"]*3600,end["seconds"])
          and 0 < r["peak_bytes"] <= r["peak_reserved"], "DScale10 evaluation cost")
    return dict(meta,mode=meta["phase"],reused=int(meta["phase"] == "new"),artifact=str(d),
                train_label=owner,train_evidence=digest(init.parent/"evidence.json"),register=digest(reg),
                predictions_sha256=files["pred.jsonl"]["sha256"],layouts_sha256=files["layouts.jsonl.gz"]["sha256"],
                uuid=rec["hardware"]["uuid"],gpu_hours=rec["gpu_hours"],gpu_s=end["seconds"],
                worker_s=r["wall_s"],peak_bytes=r["peak_bytes"],peak_reserved=r["peak_reserved"])


def collect(tmp,reports):
    rows,locks,data,controls = history(tmp)
    sources = [evidence(r) for r in controls]
    reader = SimpleNamespace(PROBE=tp,source=sc.source)
    plans = [tp.plan("recheck",*k) for k in tp.CELLS]
    runs = view_choice.jobs([p["label"] for p in plans])
    for k,p,d in zip(tp.CELLS,plans,runs,strict=True):
        report = reports[p["fit_owner"]]
        control, = (r for r in controls if r["arch"] == k[0])
        expect(report["control"],run=control["parent"],model=control["weights"],file=control["checkpoint_sha256"])
        arrays,meta = view_choice.new_run(d,"recheck",k,locks,None,report["saved"],study=reader)
        data[k] = arrays[PANEL]
        sources.append(evidence(meta))
        print(meta["label"],d.name,"verified",flush=True)
    check(all(len({r[k] for r in sources}) == 6 for k in ("run","parent","weights","checkpoint_sha256")),
          "duplicate endpoint")
    return rows,data,sources,fr.sha([locks[r["view_id"]] for r in rows])


def directional(data, rows):
    """Reuse DScale3s's four blocks and paired draws, with one fixed step and three arms."""
    states,products = sr.panel(rows)
    names = sorted({r["category"] for r in rows})
    high = pd.split(names)
    reps = pd.weights(high)
    pos = states == "visible"
    records,effects = [],[]
    for arch in sc.NETS:
        for group in sr.NEGATIVES:
            neg = ~pos if group == "both" else states == group
            base = dict(arch=arch,negatives=group,step=STEP)
            grid = {}
            for arm in ARMS:
                z = data[arch,arm,STEP]["vis_score"]
                grid[arm],counts = pd.directions(products,pos,neg,z,reps)
                records.extend(dict(**base,arm=arm,**r) for r in counts)
            for scope in (*pd.DIRECTIONS,"signed","absolute"):
                vectors = {m:grid[m][scope] for m in ARMS}
                for m,n in PAIRS:
                    vectors[m+"_minus_"+n] = vectors[m]-vectors[n]
                effects.extend(dict(**base,direction=scope,contrast=k,**pd.interval(v))
                               for k,v in vectors.items())
    groups = {"H":[n for n,h in zip(names,high) if h],"L":[n for n,h in zip(names,high) if not h]}
    return records,effects,groups


def paired(data, rows):
    check(set(data) == set(KEYS), "DScale10 endpoint grid")
    states,_ = sr.panel(rows)
    weights = fc.product_matrix([r["category"] for r in rows])
    binary = {"singles","joint_strict","vis_hit","type_hit","loc_hit","vis_alarm"}
    fields = [(k,"all") for k in ("ce","vis_ce","type_ce","loc_ce","hit","singles","auroc")]
    fields += [(k,"visible") for k in ("singles","joint_strict","type_hit","loc_hit")]
    fields += [(k,s) for k in ("vis_alarm","vis_hit") for s in ("visible","normal","invisible")]
    out = []
    for field,subset in fields:
        keep = states == subset if subset != "all" else np.ones(len(rows),bool)
        w = weights[:,keep]
        valid = w.sum(axis=1) > 0
        w = w[valid]
        check(len(w) > 0, "empty product draws")
        w /= w.sum(axis=1,keepdims=True)
        for a in sc.NETS:
            raw,stats = {},{}
            for m in ARMS:
                key = "vis_score" if field == "auroc" else field
                x = np.asarray(data[a,m,STEP][key],float)
                check(x.shape == states.shape and np.isfinite(x).all() and
                      (field not in binary or np.isin(x,[0.,1.]).all()), "invalid metric "+field)
                raw[m] = x[keep]
                stats[m] = auc_draws(rows,x,w) if field == "auroc" else np.r_[raw[m].mean(),w@raw[m]]
            for m,n in PAIRS:
                diff = stats[m]-stats[n]
                lo,hi = fc.ci(diff[1:])
                up = down = None
                if field in binary:
                    up,down = int((raw[m]>raw[n]).sum()),int((raw[m]<raw[n]).sum())
                out.append(dict(arch=a,contrast=m+"_minus_"+n,step=STEP,metric=field,subset=subset,
                                n=int(keep.sum()),before=stats[n][0],after=stats[m][0],delta=diff[0],
                                lo=lo,hi=hi,draws=len(w),up=up,down=down))
    return out


def score(out, spec, reports, start):
    with TemporaryDirectory(dir=ROOT/"tmp") as tmp:
        rows,data,sources,trace = collect(Path(tmp),reports)
        records,effects,groups = directional(data,rows)
        comparisons = paired(data,rows)
        metrics = [dict(arch=a,mode=m,step=t,**fc.line(rows,data[a,m,t],PANEL,"all")) for a,m,t in KEYS]
        d = Path(tmp)/"tables"
        d.mkdir()
        for name,items in (("metrics",metrics),("sources",sources),("direction",records),
                           ("effects",effects),("comparisons",comparisons)):
            fc.save(d,name,items)
        new(d/"summary.json",dict(
            kind="score-only",stage="recheck",version=tp.VERSION,run=out.name,command=sys.orig_argv,
            start=start,end=stamp(),host=socket.gethostname(),cpus=sorted(os.sched_getaffinity(0)),
            python=sys.version,numpy=np.__version__,gpu_hours=0,model=REVISION,dataset=REAL,env=tp.ts.ft.ENV,
            config=digest(EXP/tp.SPEC),release=spec["common"],choice=str(sr.CHOICE),recheck=str(sr.RECHECK),
            panel=tp.fp.LOCK[PANEL],input_trace=trace,objects=len(rows),products=24,groups=groups,mix=pd.MIX,
            step=STEP,query_tokens=64,reference_tokens=16,draws=fc.DRAWS,seed=fc.SEED,
            added_recheck_gpu_hours=math.fsum(r["gpu_hours"] for r in sources if not r["reused"]),
            reused_recheck_gpu_hours=math.fsum(r["gpu_hours"] for r in sources if r["reused"]),
            modules={**sc.modules(),**tp.modules(("tilt_score","tilt_probe","tilt_train","tail_probe",
                    "tail_seeds","product_direction","scale_ranking","scale_prior","large_choice","view_choice")),
                     "test_tilt_score":digest(EXP/"tests/test_tilt_score.py")},
            outputs={p.name:digest(p) for p in d.iterdir()}))
        check(not out.exists(), "new output")
        d.rename(out)
    print(out,digest(out/"summary.json"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--write-configs",action="store_true")
    action.add_argument("--out",type=Path)
    args = cli.parse_args()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == "" and (fc.DRAWS,fc.SEED) == (2000,20261228),
          "DScale10 CPU and draw settings")
    start = stamp()
    disk()
    path = EXP/tp.SPEC
    if args.write_configs:
        check(not path.exists(), "new tilt config")
        spec,_ = tp.grid()
        new(path,spec)
        print(path,digest(path))
    else:
        out = args.out
        check(out.parent == ROOT/"scores" and out.resolve() == out and not out.exists(), "fresh score directory")
        spec,reports = tp.grid()
        check(identical(read(path),spec), "DScale10 configuration drift")
        score(out,spec,reports,start)


if __name__ == "__main__":
    main()

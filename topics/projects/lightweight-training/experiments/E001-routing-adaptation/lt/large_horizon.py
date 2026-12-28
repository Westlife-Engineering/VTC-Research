"""DScale5c. Export the fixed replay pair, or verify all six endpoints at step 960."""
import argparse
import math
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from . import fit_choice as fc, fit_read as fr, horizon_probe as hp, large_choice as lc
from . import scale_choice as sc, scale_ranking as sr, view_choice
from .exposure_audit import expect, read
from .horizon_probe import CELLS, NETS, PANEL, REUSED, SCALE, SELECT, SPEC, STEP
from .locks import REAL, REVISION, ROOT, digest, disk
from .records import EXP, REGISTER, new, stamp
from .schedule_train import identical
from .score_io import check
from .tail_probe import modules, summary

KEYS = CELLS + REUSED
PAIRS = (("camera","replay"), ("newnormal","camera"))
OLD_FILES = ("branches.json","sources.csv","metrics.csv","cost.csv","comparisons.csv")


def accepted(path,sha):
    f = path/"summary.json"
    check(path.parent == ROOT/"scores" and f.resolve() == f and digest(f) == sha, "DScale5 recheck SHA")
    r = summary(path,OLD_FILES)
    expect(r,stage="recheck",version=lc.lp.VERSION,choice=digest(SELECT/lc.RECEIPT),
           scale=digest(SCALE/sc.RECEIPT),draws=fc.DRAWS,seed=fc.SEED,modules=lc.modules())
    check(r["outputs"]["branches.json"] == digest(SELECT/"branches.json"), "DScale5 training changed")


def metrics(rows,data):
    return [dict(arch=a,mode=m,step=t,**fc.line(rows,arr,PANEL,"all")) for (a,m,t),arr in data.items()]


def history(tmp,path,sha,points):
    # Replay the originally admitted set with its own gate and DScale3 parent layout locks.
    accepted(path,sha)
    locks = {}
    scale = sc.audit_receipt(SCALE/sc.RECEIPT)
    old,sources,_,cost = lc.collect(SCALE/sc.RECEIPT,scale,points,locks,SELECT/lc.RECEIPT)
    receipt = read(SELECT/lc.RECEIPT)
    check(lc.weights_of(sources) == {(a,m,t):h for a,m,t,h in receipt["selected_weights"]},
          "DScale5 weights changed")
    rows,w = sc.cohort("recheck")
    for name,items in (("sources",sources),("cost",cost),("metrics",metrics(rows,old)),
                       ("comparisons",lc.paired(old,rows,receipt["decisions"],w))):
        fc.save(tmp,name,items)
        file = name+".csv"
        check(digest(tmp/file) == digest(path/file), "DScale5 replay mismatch "+file)
    controls = [r for r in sources if r["step"] == STEP]
    check(len(controls) == 4 and {(r["arch"],r["mode"],r["step"]) for r in controls} == set(REUSED),
          "DScale5 controls")
    return rows,locks,{k:old[k] for k in REUSED},controls


def evidence(meta):
    d = hp.ts.run_dir(meta["run"])
    c,files = fr.receipt(d,"eval")
    reg = REGISTER/(d.name+".json")
    rec,req,end,r = map(read,(reg,d/"request.json",d/"exit.json",d/"result.json"))
    init = hp.ts.run_dir(meta["parent"])/f"step-{STEP:05d}.pt"
    check(init.resolve() == init == Path(c["init"]) and init.parent.name in c["parents"]
          and c["manifests"] == hp.HOST["manifests"] and c["env_hash"] == hp.ts.ft.ENV
          and fr.weight(init,c["fit_owner"],meta["arch"],STEP) == (meta["weights"],meta["checkpoint_sha256"]),
          "DScale5c checkpoint or panel")
    expect(rec,run_id=d.name,label=meta["label"],parent_run_ids=c["parents"],git_commit=c["commit"],
           experiment_id="E001",model_revision=REVISION,dataset_revision=REAL,
           snapshot_uri=c["source_dir"],working_tree_hash=c["source_hash"],environment=c["env_hash"],
           command=req["command"],split=[PANEL],gpu_hours=end["gpu_hours"])
    expect(rec["hardware"],host="gpu41",uuid=req["state"]["uuid"],device="NVIDIA GeForce RTX 3090")
    expect(r,counts={PANEL:576},predictions=1728,cache_hits=1152,cache_writes=0,
           checkpoint=STEP,weights=meta["weights"])
    check(0 < r["wall_s"] < end["seconds"] < 1740 and math.isclose(rec["gpu_hours"]*3600,end["seconds"])
          and 0 < r["peak_bytes"] <= r["peak_reserved"], "DScale5c cost")
    return dict(meta,mode=meta["phase"],reused=int(meta["phase"]!="replay"),artifact=str(d),
                train_label=c["fit_owner"],train_evidence=digest(init.parent/"evidence.json"),register=digest(reg),
                predictions_sha256=files["pred.jsonl"]["sha256"],layouts_sha256=files["layouts.jsonl.gz"]["sha256"],
                uuid=rec["hardware"]["uuid"],gpu_hours=rec["gpu_hours"],gpu_s=end["seconds"],
                worker_s=r["wall_s"],peak_bytes=r["peak_bytes"],peak_reserved=r["peak_reserved"])


def collect(tmp,path,sha,points):
    rows,locks,data,controls = history(tmp,path,sha,points)
    sources = [evidence(r) for r in controls]
    reader = SimpleNamespace(PROBE=hp,source=lc.source)
    runs = view_choice.jobs([hp.plan("recheck",*k)["label"] for k in CELLS])
    for k,d in zip(CELLS,runs,strict=True):
        arrays,meta = view_choice.new_run(d,"recheck",k,locks,None,points[k],study=reader)
        data[k] = arrays[PANEL]
        sources.append(evidence(meta))
        print(meta["label"],d.name,"verified",flush=True)
    check(all(len({r[field] for r in sources}) == 6 for field in ("run","parent","weights","checkpoint_sha256"))
          and sum(r["reused"] for r in sources) == 4, "DScale5c duplicate or missing checkpoint")
    return rows,data,sources,fr.sha([locks[r["view_id"]] for r in rows])


def paired(data,rows):
    """One product draw matrix shared by six arms and both differences of differences."""
    check(data.keys() == set(KEYS), "DScale5c endpoint grid")
    states,_ = sr.panel(rows)
    weights = fc.product_matrix([r["category"] for r in rows])
    fields = [(k,"all") for k in ("ce","vis_ce","type_ce","loc_ce")]
    fields += [(k,"visible") for k in ("singles","joint_strict")]
    fields += [("vis_alarm",s) for s in ("visible","normal","invisible")]
    out = []
    for field,subset in fields:
        keep = states == subset if subset != "all" else np.ones(len(rows),bool)
        binary = subset != "all"
        w = weights[:,keep]
        check(len(w) == fc.DRAWS and (w.sum(axis=1)>0).all(), "empty product draw")
        w /= w.sum(axis=1,keepdims=True)
        values = {}
        for a,m,t in KEYS:
            x = np.asarray(data[a,m,t][field],float)
            check(x.shape == states.shape and np.isfinite(x).all() and (x>=0).all()
                  and (not binary or np.isin(x,[0.,1.]).all()), "invalid metric "+field)
            values[a,m] = x[keep]
        for right,left in PAIRS:
            changes = {a:values[a,right]-values[a,left] for a in NETS}
            pairs = [(a,values[a,left],values[a,right]) for a in NETS]
            pairs.append(("interaction",changes["m512"],changes["t320"]))
            for arch,before,after in pairs:
                delta = after-before
                lo,hi = fc.ci(w@delta)
                transitions = binary and arch != "interaction"
                out.append(dict(arch=arch,contrast=right+"_minus_"+left,step=STEP,metric=field,
                                subset=subset,n=int(keep.sum()),before=float(before.mean()),
                                after=float(after.mean()),delta=float(delta.mean()),lo=lo,hi=hi,
                                draws=len(w),up=int((delta>0).sum()) if transitions else None,
                                down=int((delta<0).sum()) if transitions else None))
    return out


def score(out,path,sha,spec,points,curve,start):
    with TemporaryDirectory(dir=ROOT/"tmp") as tmp:
        rows,data,sources,trace = collect(Path(tmp),path,sha,points)
        d = Path(tmp)/"tables"
        d.mkdir()
        for name,items in (("curve",curve),("sources",sources),("metrics",metrics(rows,data)),
                           ("comparisons",paired(data,rows))):
            fc.save(d,name,items)
        new(d/"summary.json",dict(
            kind="score-only",stage="recheck",version=hp.VERSION,run=out.name,command=sys.orig_argv,
            start=start,end=stamp(),host=socket.gethostname(),cpus=sorted(os.sched_getaffinity(0)),
            python=sys.version,numpy=np.__version__,gpu_hours=0,model=REVISION,dataset=REAL,env=hp.ts.ft.ENV,
            config=digest(EXP/SPEC),release=spec["common"],recheck=str(path),recheck_sha256=sha,
            panel=hp.fp.LOCK[PANEL],input_trace=trace,objects=len(rows),products=24,step=STEP,
            query_tokens=64,reference_tokens=16,draws=fc.DRAWS,seed=fc.SEED,
            added_recheck_gpu_hours=math.fsum(r["gpu_hours"] for r in sources if not r["reused"]),
            reused_recheck_gpu_hours=math.fsum(r["gpu_hours"] for r in sources if r["reused"]),
            modules={**lc.modules(),**modules(("large_horizon","horizon_probe","tail_probe",
                                               "tail_seeds","scale_ranking")),
                     "test_large_horizon":digest(EXP/"tests/test_large_horizon.py")},
            outputs={p.name:digest(p) for p in d.iterdir()}))
        check(not out.exists(), "new output")
        d.rename(out)
    print(out,digest(out/"summary.json"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--write-configs",action="store_true")
    action.add_argument("--out",type=Path)
    cli.add_argument("--recheck",type=Path)
    cli.add_argument("--recheck-sha")
    args = cli.parse_args()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == "" and (fc.DRAWS,fc.SEED) == (2000,20261228),
          "DScale5c CPU and draws")
    start = stamp()
    disk()
    spec,points,curve = hp.grid()
    path = EXP/SPEC
    if args.write_configs:
        check(args.recheck is None and args.recheck_sha is None and not path.exists(), "new config only")
        for job in spec["jobs"]:
            expect(lc.lp.parent_snapshot({**hp.HOST,**job}),model=job["horizon_weights"])
        new(path,spec)
        print(path,digest(path))
    else:
        out = args.out
        check(out.parent == ROOT/"scores" and out.resolve() == out and not out.exists(), "fresh score directory")
        check(args.recheck is not None and args.recheck_sha and identical(read(path),spec),
              "DScale5 recheck, SHA and unchanged DScale5c config required")
        score(out,args.recheck,args.recheck_sha,spec,points,curve,start)


if __name__ == "__main__":
    main()

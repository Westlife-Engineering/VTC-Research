"""A12. Verify A8-style warmup at new peaks, including the empty optimizer at step zero."""
import argparse
from copy import deepcopy
import csv
import math
import os
from pathlib import Path
from statistics import fmean
import sys

import torch
from . import recipe_motion as rm, schedule_train as st, supervision_ledger as sl
from .locks import ROOT, digest
from .records import EXP, REGISTER, RUNS, labels, new, read
from .score_io import check

SPEC = "configs/a12-train.json"
PLAN = "2f25728e01833088411a831df67cf759c01a036f0bef6b5017c10dde938fd26f"
LOCK = "b6527c0a22772c6f18f533c5725f9b8f6bd581b51a9380d66bb4d0f46877ebf4"
RATES = {"slow":5e-5, "base":1e-4, "fast":2e-4}
PAIRS = (("fast","base"),("base","slow"))


def roster():
    folder = ROOT/"scores"/"a12-prereg"
    check(digest(folder/"PEAK-EVAL.md") == PLAN and
          digest(folder/"a12-train.json") == digest(EXP/SPEC) == LOCK, "peak preregistration")
    raw = read(EXP/SPEC)
    cells = {}
    for j in raw["jobs"]:
        spec = dict(raw["common"], **j)
        tag, mode, arch = j["label"].split("-")
        check(tag=="A12" and arch in rm.BOTH and mode in ("fast","slow") and
              j["arch"]==arch and spec["lr"]==RATES[mode], "training label")
        rates = sl.schedule_rates(spec,384)
        check(st.rates(spec,384)==rates and math.isclose(math.fsum(rates),192*spec["lr"]) and
              rates.count(0.)==1 and rates[15]==spec["lr"] and rates[-1]==0., "training plan")
        cells[arch,mode] = spec
    check(len(cells) == len(raw["jobs"]) == 4, "coverage")
    return cells


def peak_initial(old, actual, peak):
    """Require identical weights, RNG, and optimizer settings except the four peak entries."""
    check(not old["opt"]["state"] and old["step"] == 0 and
          old["scheduler"]["base_lrs"] == old["scheduler"]["_last_lr"] == [1e-4],
          "old optimizer not initialized")
    ref = dict(old,opt=deepcopy(old["opt"]),scheduler=deepcopy(old["scheduler"]))
    group, = ref["opt"]["param_groups"]
    check(group["lr"] == group["initial_lr"] == 1e-4, "parent rate")
    group.update(lr=peak,initial_lr=peak)
    ref["scheduler"].update(base_lrs=[peak],_last_lr=[peak])
    check(st.identical(ref,actual), "unexpected initialization mismatch")


def audit(d, spec, previous, sl1):
    arch = spec["arch"]
    chain = [d]
    while True:
        c = read(chain[-1]/"config.json")
        check(all(c[k]==v for k,v in spec.items() if k!="parents"), "configuration")
        src = Path(c["source_dir"])
        files = read(src/"sha256.json")
        for name in ("lt/schedule_train.py",SPEC):
            check(files[name]==digest(src/name)==digest(EXP/name), "source")
        parents = list(spec["parents"])
        if "resume" in c:
            parent = Path(c["resume"]).parent
            check(parent.resolve()==parent and parent.parent==RUNS and parent not in chain, "resume")
            chain.append(parent)
            parents.append(parent.name)
        check(sorted(c["parents"])==sorted(parents), "parent coverage")
        if "resume" not in c:
            break
    parent, lock = st.ORIGINAL[arch]
    check([parent]==spec["parents"] and digest(RUNS/parent/"evidence.json")==lock,"prefix")
    reg = {v:read(REGISTER/(v+".json")) for v in [parent]+[p.name for p in chain]}
    summary, proof, history, _, _ = sl.audit(d,reg)
    check(summary["steps"]==384 and summary["measured_changes"]==summary["nonzero_lr"]==383 and
          summary["input_trace"]==sl1["input_trace"] and
          all(history[0][k]==v for k,v in previous["first_gradients"].items()), "training path")
    check(proof["stream"]==previous["stream"] and
          proof["checkpoints"][0]["model"]==previous["saved"]["0"]["weights"], "initialization")
    root = chain[-1]
    ref = st.checkpoint(RUNS/parent,read(RUNS/parent/"evidence.json"),0)
    peak_initial(ref,torch.load(root/"step-00000.pt",map_location="cpu",weights_only=False),spec["lr"])
    track = {}
    for t in rm.TIMES:
        part, = [v for v in proof["segments"] if v["first"] <= max(1,t) <= v["last"]]
        track[t] = dict(proof["checkpoints"][t],run=part["run"])
    return summary,proof,history,track


def motion(data):
    for a in rm.BOTH:
        for m,ref in [(m,m) for m in RATES] + list(PAIRS):
            x,y = data[a,"warm_"+m],data[a,ref]
            origin = rm.tensor(y[0],0)
            rm.same(rm.tensor(x[0],0),origin)
            for t in rm.TIMES[1:]:
                p,q = rm.tensor(x[t],t),rm.tensor(y[t],t)
                yield dict(arch=a,step=t,cosine_peak=RATES[m],constant=RATES[ref],
                           equal_sum=int(t==384 and (m,ref) in PAIRS),
                           **rm.contrast(p,origin,q,origin))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rate","ledger","out"):
        parser.add_argument("--"+name,required=True,type=Path)
    args = parser.parse_args()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU only")
    for d in (args.rate,args.ledger,args.out):
        check(d.resolve()==d and d.parent==ROOT/"scores", "directory")
    check(not args.out.exists(), "new score directory")
    specs = roster()
    data = rm.load(args.rate,args.ledger)
    base = read(args.rate/"summary.json")["runs"]
    prev = read(args.ledger/"evidence.json")["records"]
    reports, rows, blocks = {}, [], []
    pairs = labels(*(v["label"] for v in specs.values()))
    for ((a,m),spec),d in zip(specs.items(),pairs,strict=True):
        old = base["A2-original" if a=="m512" else "A6-original-t320"]
        control = prev["A8-warm_cosine-"+a]["full_exposure"]
        row,proof,history,data[a,"warm_"+m] = audit(d,spec,old,control)
        rows.append(row)
        reports[spec["label"]] = proof
        data[a,"warm_base"] = data[a,"warm_cosine"]
        for i in range(0,384,96):
            h = history[i:i+96]
            blocks.append(dict(label=spec["label"],first=i+1,last=i+96,
                               ce=fmean(u["ce"] for u in h),max_grad=max(u["grad"] for u in h),
                               path=math.fsum(u["update_norm"] for u in h),lr_final=h[-1]["lr"],
                               lr_sum=math.fsum(u["lr"] for u in h)))
        print(spec["label"],row["gpu_s"],flush=True)
    motions = list(motion(data))
    check(len(rows)==4 and len(motions)==40, "coverage")
    args.out.mkdir()
    outputs = {}
    for file,items in (("cost.csv",rows),("motion.csv",motions),("segments.csv",blocks)):
        path = args.out/file
        with path.open("x",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(items)
        outputs[file]=digest(path)
    new(args.out/"summary.json",dict(argv=sys.argv,rate=digest(args.rate/"summary.json"),
                                    ledger=digest(args.ledger/"evidence.json"),prereg=PLAN,config=LOCK,
                                    modules={k.__name__:digest(k.__file__) for k in (sl,st,rm)},
                                    script=digest(__file__),receipts=reports,outputs=outputs))
    print(args.out,digest(args.out/"summary.json"))


if __name__ == "__main__":
    main()

"""Parameter displacements in A7/A8, anchored to the same AdamW start and stream."""
import argparse
import csv
import math
from pathlib import Path
import sys

import torch

from . import rate_training as rate, supervision_ledger as sl
from .locks import ROOT, digest
from .records import RUNS, new, read
from .score_io import check

TIMES = (0, 96, 192, 288, 384)
NETS = ("m128", "m512", "m1536", "t320")
BOTH = ("m512", "t320")
WARM = ("warm_constant", "warm_cosine")
DECAY = ("constant", "tail_cosine")


def displacement(x, y):
    check(list(x) == list(y), "parameter order")
    result = {}
    for name in x:
        check(x[name].shape == y[name].shape and x[name].dtype == y[name].dtype == torch.float32,
              "parameter dimensions")
        result[name] = x[name].double() - y[name].double()
    return result


def norm(x):
    return math.hypot(*(float(t.norm()) for t in x.values()))


def contrast(current, previous, reference, start):
    """The reference is a parallel trajectory at matching endpoints."""
    a, b = displacement(current, previous), displacement(reference, start)
    n, r = norm(a), norm(b)
    check(min(n,r) > 0 and math.isfinite(n+r), "missing displacement")
    cos = sum(float((a[k]*b[k]).sum()) for k in a) / (n*r)
    check(abs(cos) <= 1+1e-10, "angle")
    return dict(norm=n, control=r, ratio=n/r, cosine=max(-1., min(1.,cos)),
                residual=math.sqrt(max(0.,1-cos**2)), along=n/r*cos,
                separation=norm(displacement(current, reference)),
                up=norm({k:v for k,v in a.items() if k.startswith("up.")}),
                down=norm({k:v for k,v in a.items() if k.startswith("down.")}))


def tensor(row, step):
    path = RUNS/row["run"]/f"step-{step:05d}.pt"
    check(path.resolve() == path and path.parent.parent == RUNS and
          digest(path) == row["file"] == read(path.parent/"evidence.json")[path.name]["sha256"],
          "checkpoint digest")
    state = torch.load(path, map_location="cpu", weights_only=False)
    check(state["step"] == step and state["stream"] == rate.STREAM, "step/stream")
    return state["weights"]


def same(x,y):
    check(list(x) == list(y) and all(torch.equal(x[k],y[k]) for k in x), "different starting weight")


def load(rate_dir, ledger_dir):
    report = read(rate_dir/"summary.json")
    evidence = read(ledger_dir/"evidence.json")
    check(not report["preflight"] and report["script"] == digest(rate.__file__) and
          evidence["tool"] == digest(sl.__file__) and
          all(digest(rate_dir/k) == h for k,h in report["outputs"].items()) and
          all(digest(ledger_dir/(k+".csv")) == evidence[k] for k in ("summary","steps")), "audits")
    data = {}
    for a in NETS:
        base = "A2-original" if a == "m512" else "A6-original-"+a
        for m in ("base", "slow", "fast"):
            label = base if m=="base" else f"A7-{m}-{a}"
            saved = report["runs"][label]["saved"]
            data[a,m] = {t:saved[str(t)] for t in TIMES}
            if m != "base":
                marks = evidence["records"][label]["checkpoints"]
                check(all(marks[str(t)]["file"] == data[a,m][t]["file"] for t in TIMES),
                      "A7 receipts disagree")
        if a not in BOTH:
            continue
        for m in WARM+DECAY:
            record = evidence["records"][f"A8-{m}-{a}"]
            runs = [v["run"] for v in record["segments"]]
            track = {}
            for t in TIMES:
                if m in DECAY and t <= 288:
                    track[t] = data[a,"base"][t]
                    continue
                mark = record["checkpoints"][str(t)]
                candidates = [run for run in runs if (RUNS/run/f"step-{t:05d}.pt").is_file()]
                check(len(candidates)==1, "ambiguous save")
                track[t] = dict(mark,run=candidates[0])
            if m in DECAY:
                check(record["prefix"]["checkpoint"] == track[288]["file"], "fork")
            data[a,m] = track
    return data


def measurements(data):
    for a in NETS:
        base = {t:tensor(r,t) for t,r in data[a,"base"].items()}
        for (net,m), track in data.items():
            if net != a:
                continue
            old = tensor(track[0],0)
            same(old,base[0])
            for lo,t in zip(TIMES,TIMES[1:]):
                curr = tensor(track[t],t)
                if m == "constant" or m == "tail_cosine" and t <= 288:
                    same(curr,base[t])
                for begin in ([0,lo] if lo else [0]):
                    yield dict(arch=a, mode=m, start=begin, end=t, control_end=t,
                               **contrast(curr,old if begin else base[0],base[t],base[begin]))
                if (m,t) in (("fast",96),("slow",384),("warm_cosine",384)):
                    yield dict(arch=a, mode=m, start=0, end=t, control_end=192,
                               **contrast(curr,base[0],base[192],base[0]))
                old = curr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("rate","ledger","out"):
        p.add_argument("--"+name,required=True,type=Path)
    args = p.parse_args()
    for d in (args.rate,args.ledger,args.out):
        check(d.resolve()==d and d.parent==ROOT/"scores", "score location")
    data = load(args.rate,args.ledger)
    rows = list(measurements(data))
    check(len(data)==20 and len(rows)==150, "coverage")
    args.out.mkdir()
    with (args.out/"motion.csv").open("x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    new(args.out/"summary.json",dict(argv=sys.argv,tool=digest(__file__),rate=digest(args.rate/"summary.json"),
                                     ledger=digest(args.ledger/"evidence.json"),
                                     outputs={"motion.csv":digest(args.out/"motion.csv")}))
    print(len(rows),args.out,digest(args.out/"summary.json"))


if __name__ == "__main__":
    main()

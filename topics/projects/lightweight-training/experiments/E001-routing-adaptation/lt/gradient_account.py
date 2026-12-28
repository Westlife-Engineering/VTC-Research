"""Audit all eight A10 training trajectories and the two frozen original-CE controls on CPU."""
import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
from statistics import fmean
import sys
import time

from . import gradient_probe as gp, null_gradient as ng, recipe_motion as motion
from . import supervision_ledger as sl
from .exposure_audit import expect, read
from .fit_choice import save
from .locks import ROOT, digest, disk
from .rate_training import assigned
from .records import EXP, REGISTER, RUNS, new
from .score_io import check
from .view_choice import jobs

CONFIG = EXP/"configs/a10-train.json"
STATES = {"normal": 2, "invisible": 2, "visible": 4}
COSTS = ("optimizer_s", "wall_s", "gpu_s", "cache_hits", "cache_writes", "teacher_calls")


def roster(ids):
    gp.prereg()
    check(digest(CONFIG) == gp.TRAIN_SHA and digest(ng.TRAINING) == ng.LOCK, "training locks")
    names = [j["label"] for j in read(CONFIG)["jobs"]]
    check(len(names) == 8 and set(names) == {f"A10-{m}-{a}" for m in ng.MODES for a in ng.BASE},
          "training grid")
    if ids is None:
        ids = [d.name for d in jobs(names)]
    owners = assigned(ids, dict.fromkeys(names))
    return {label: owners[label] for label in names}


class Blocks:
    """Second Exposure passed to sl.process, reset after each 96 steps, even across resumes."""
    def __init__(self):
        self.current = sl.Exposure()
        self.losses = []
        self.windows = {}

    def observe(self, row, item):
        self.current.observe(row, item)
        self.losses.append(item["ce"])
        if len(self.losses) % (96*8) == 0:
            self.windows[len(self.losses)//8] = self.current.summary()
            self.current = sl.Exposure()


def gradient_rows(audit, groups):
    """fit.training checks the 2/2/4 composition of every step before ng.audit returns."""
    check(groups.keys() == audit["gradients"].keys() ==
          {f+"_"+s for f in ng.worker.SINGLES for s in STATES}, "gradient groups")
    for key, values in sorted(groups.items()):
        field, state = key.split("_")
        count = STATES[state]
        treated = field != "vis" and (audit["mode"] == "both" or
                                     (audit["mode"] == "positive") == (state == "visible"))
        check(len(values) == count*384 and all(v["changed"] == treated for v in values)
              and ng.summarize(values) == audit["gradients"][key], "gradient coverage "+key)
        for lo, hi in [(t-96, t) for t in ng.STEPS] + [(0,384)]:
            part = values[lo*count:hi*count]
            stats = ng.summarize(part)
            yield dict(label=audit["label"], arch=audit["arch"], mode=audit["mode"],
                       first=lo+1, last=hi, field=field, state=state, **stats,
                       norm_delta=stats["norm"]-stats["reference"],
                       abs_norm_delta=fmean(abs(v["norm"]-v["reference"]) for v in part))


def accounting(label, audit):
    """Read only files covered by the A6 training lock or the just-verified A10 audit."""
    book, blocks, history, groups = sl.Exposure(), Blocks(), [], defaultdict(list)
    costs = dict.fromkeys(COSTS, 0)
    costs["peak_bytes"] = 0
    for rec in audit["runs"]:
        d = RUNS/rec["run"]
        reg = REGISTER/(d.name+".json")
        check(d.parent == RUNS and d.resolve() == d and digest(reg) == rec["register"]
              and digest(d/"evidence.json") == rec["evidence"]
              and all(digest(d/k) == v for k,v in rec["files"].items()), "training evidence "+label)
        c, r = read(d/"config.json"), read(d/"result.json")
        expect(c, label=label, action="train", arch=audit["arch"], panels=[ng.PANEL.stem])
        expect(r, initial_step=len(history), step=rec["step"], stream=audit["stream"], teacher_calls=0)
        lo, hi = len(history), r["step"]
        routes = sl.process(d, c, read(d/"stream.json"), lo, hi, [ng.fit.LR]*384, history, book, blocks)
        gpu = read(d/"exit.json")["seconds"]
        check(routes == r["training_routes"] and 0 < sum(u["seconds"] for u in history[lo:])
              <= r["optimizer_s"] < r["wall_s"] < gpu < 1740
              and math.isclose(gpu, read(reg)["gpu_hours"]*3600), "cost or route mismatch")
        for key in COSTS:
            costs[key] += gpu if key == "gpu_s" else r[key]
        costs["peak_bytes"] = max(costs["peak_bytes"], r["peak_bytes"])
        if audit["mode"] != "original":
            rows = sl.training(ng.PANEL.stem)[8*lo:8*hi]
            ng.gradients(d/ng.TRACE, rows, blocks.losses[8*lo:8*hi], audit["mode"], groups)
    check(len(history) == 384 and set(blocks.windows) == set(ng.STEPS), "step coverage")
    expect(book.summary(), events=3072, objects=3072, images=3072, visual_inputs=3072,
           questions=9216, qids=9216, semantic=9216, refs=120, ref_objects=24,
           query_tokens=9216*64, ref_tokens=9216*16)
    costs.update(gpu_hours=costs["gpu_s"]/3600, cache_misses=6144-costs["cache_hits"])
    check(costs["cache_misses"] >= costs["cache_writes"] >= 0, "cache counts")
    gradients = [] if audit["mode"] == "original" else list(gradient_rows(audit,groups))
    windows = {}
    for t in ng.STEPS:
        prefix = book.prefixes[t].copy()
        del prefix["step_s"], prefix["nonzero_lr"]
        windows["prefix",t] = prefix
        windows["block",t] = blocks.windows[t]
    return windows, history, costs, gradients


def metrics(part):
    rates = [u["lr"] for u in part]
    check(all(u["grad"] > 0 and u["lr"] == ng.fit.LR for u in part), "inactive optimizer step")
    return dict(steps=len(part), nonzero_lr_grad=sum(u["lr"] > 0 and u["grad"] > 0 for u in part),
                measured_changes=None, lr_min=min(rates), lr_max=max(rates), lr_sum=math.fsum(rates),
                step_s=math.fsum(u["seconds"] for u in part), ce=fmean(u["ce"] for u in part),
                grad_rms=math.sqrt(fmean(u["grad"]**2 for u in part)),
                grad_max=max(u["grad"] for u in part), up_mean=fmean(u["up"] for u in part),
                down_mean=fmean(u["down"] for u in part))


def checkpoints(audit):
    return {t:motion.tensor(audit["saved"][t],t) for t in (0,*ng.STEPS)}


def trajectory(label, audit, ref, weights, control, history, windows, costs):
    motion.same(weights[0], control[0])
    for key in ("inputs","stream","first_ce","arch","steps"):
        check(audit[key] == ref[key], "control mismatch "+key)
    arch = audit["arch"]
    for (scope, hi), exposure in windows.items():
        lo = hi-96 if scope == "block" else 0
        move = motion.contrast(weights[hi], weights[lo], control[hi], control[lo])
        row = dict(label=label, arch=arch, mode=audit["mode"], baseline=ng.BASE[arch],
                   run=audit["runs"][-1]["run"], trainable=ng.fit.PARAMS[arch], scope=scope, first=lo+1, last=hi,
                   **exposure, **metrics(history[lo:hi]),
                   **{"move_"+k:v for k,v in move.items()})
        row.update(costs if (lo,hi) == (0,384) else dict.fromkeys(costs))
        yield row


def collect(owners):
    frozen = read(ng.TRAINING)["runs"]
    training, steps, gradients, branches = [], [], [], {}
    shared = None
    for arch, name in ng.BASE.items():
        ref = frozen[name]
        ref["saved"] = {int(k):v for k,v in ref["saved"].items()}
        control = checkpoints(ref)
        for mode in ("original", *ng.MODES):
            label = name if mode == "original" else f"A10-{mode}-{arch}"
            if mode == "original":
                audit, weights = ref, control
            else:
                audit = ng.audit(owners[label])
                expect(audit, label=label, arch=arch, mode=mode, baseline=name, steps=384)
                branches[label] = audit
                weights = checkpoints(audit)
            windows, history, costs, parts = accounting(label, audit)
            if shared is None:
                shared = windows
            check(windows == shared, "unmatched exposure "+label)
            training.extend(trajectory(label,audit,ref,weights,control,history,windows,costs))
            steps.extend(dict(label=label,**u) for u in history)
            gradients.extend(parts)
            print(label, audit["runs"][-1]["run"], "verified", round(costs["gpu_s"],2), flush=True)
    return branches, training, steps, gradients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="fresh directory under $LT_ROOT/scores")
    parser.add_argument("--runs", nargs=8, help="eight registered A10 training IDs in any order")
    args = parser.parse_args()
    started = time.monotonic()
    d = args.out
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    check(d.parent == ROOT/"scores" and d.resolve() == d and not d.exists(), "fresh output")
    disk(1 << 26)
    owners = roster(args.runs)
    branches, training, steps, gradients = collect(owners)
    d.mkdir()
    new(d/"branches.json", branches)
    save(d, "training", training)
    save(d, "steps", steps)
    save(d, "gradients", gradients)
    new(d/"summary.json", dict(stage="training", command=sys.orig_argv, runs=owners,
        config=gp.TRAIN_SHA, preregistration=gp.PLAN_SHA, manifest=digest(ng.PANEL),
        controls=ng.BASE, a6=str(ng.TRAINING), a6_sha256=ng.LOCK, cpu=sorted(os.sched_getaffinity(0)),
        gpu_hours=sum(r["gpu_hours"] or 0 for r in training if r["mode"] != "original"),
        modules={k:digest(Path(__file__).with_name(k+".py")) for k in
                 ("gradient_account","gradient_probe","null_gradient","fit_training","rate_training",
                  "supervision_ledger","recipe_motion","fit_choice","view_choice")},
        elapsed=time.monotonic()-started, outputs={p.name:digest(p) for p in sorted(d.iterdir())}))
    print(d, digest(d/"summary.json"))


if __name__ == "__main__":
    main()

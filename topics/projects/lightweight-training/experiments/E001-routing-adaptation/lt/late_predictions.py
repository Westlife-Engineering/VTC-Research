"""DScale5f. Compare averaged weights with an arithmetic mixture on the original menus."""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

import numpy as np

from . import average_probe as ap, fit_choice as fc, horizon_probe as hp, large_choice as lc
from . import scale_ranking as sr, tail_probe as tp
from .average_probe import PANEL, STEPS
from .exposure_audit import expect, read
from .fit_probe import LOCK, ROUTES, SINGLES
from .locks import REAL, REVISION, ROOT, digest, disk
from .records import EXP, new, stamp
from .score_io import NONE, check, read_jsonl

VERSION = "late-predictions-v1"
PLAN = "32e78240f70d10296d4c9c0bb3405c9280cbeea652e81725a1a41de4b9c7ac82"
CELLS = [(a, m) for a, m, _ in ap.CELLS]
AVERAGE = "average"
KEYS = (*STEPS, AVERAGE)


def admit(large, horizon, average):
    """Use accepted score receipts only. Never rebuild a selection or load a checkpoint."""
    base = ("metrics.csv", "sources.csv", "comparisons.csv")
    reports = []
    for (d, sha), probe, extra in ((large, lc.lp, ("branches.json", "cost.csv")),
                                   (horizon, hp, ("curve.csv",)), (average, ap, ("geometry.csv",))):
        path = d/"summary.json"
        check(d.parent == ROOT/"scores" and path.resolve() == path and digest(path) == sha, "summary SHA")
        r = tp.summary(d, (*base, *extra))
        expect(r, stage="recheck", version=probe.VERSION, draws=fc.DRAWS, seed=fc.SEED)
        if reports:
            expect(r, kind="score-only", run=d.name, model=REVISION, dataset=REAL, env=ap.ts.ft.ENV,
                   panel=LOCK[PANEL], products=24, objects=576, query_tokens=64, reference_tokens=16,
                   recheck=str(large[0]), recheck_sha256=large[1], config=digest(EXP/probe.SPEC))
            expect(r["release"], large_choice_sha256=reports[0]["choice"], scale_choice_sha256=reports[0]["scale"],
                   large_selection_sha256=hp.SELECT_SHA, scale_selection_sha256=hp.SCALE_SHA)
        reports.append(r)
    _, h, w = reports
    expect(h, step=STEPS[0])
    expect(w, average_steps=list(STEPS), input_trace=h["input_trace"])
    spec = read(EXP/ap.SPEC)
    expect(spec, common=w["release"])
    return spec["jobs"], w["input_trace"]


def table(path, name):
    """Index the single models by step and the derived models by method."""
    rows = {}
    with (path/(name+".csv")).open() as f:
        for row in csv.DictReader(f):
            t = AVERAGE if row.get("method") == AVERAGE else int(row["step"])
            key = row["arch"], row["mode"], t
            check(key not in rows, "duplicate "+name)
            rows[key] = row
    return rows


def sources(large, horizon, average, jobs):
    """Join the four shared endpoints once, retaining the prediction digests from 5c/5e."""
    paths = (large, horizon, average)
    old, early, late = (table(p, "sources") for p in paths)
    metrics = [table(p, "metrics") for p in paths]
    single = {(a, m, t) for a, m in CELLS for t in STEPS} - set(hp.CELLS)
    check(old.keys() == single | {(a, lc.BASE, 672) for a in lc.NETS}
          and early.keys() == set(hp.CELLS + hp.REUSED)
          and late.keys() == single | {(a, m, AVERAGE) for a, m in CELLS}
          and [(j["arch"], j["large_arm"]) for j in jobs] == CELLS, "recheck grid")
    check(all(v.keys() == s.keys() for v,s in zip(metrics,(old,early,late))), "recheck metrics grid")
    result = {}
    for (a, m), job in zip(CELLS, jobs, strict=True):
        check(len(job["parents"]) == 1 and [x["step"] for x in job["average_sources"]] == list(STEPS),
              "average inputs")
        for t in KEYS:
            k = a, m, t
            step = STEPS[-1] if t == AVERAGE else t
            probe = ap if t == AVERAGE else hp if k in hp.CELLS else lc.lp
            plan = probe.plan("recheck", a, m, step)
            r = late[k] if k in late else early[k]
            expect(r, label=plan["label"], stage="recheck", phase=m, parent=job["parents"][0],
                   train_label=job["fit_owner"], step=str(step))
            checkpoint = r["last_source_sha256"] if k in late else r["checkpoint_sha256"]
            ref = job["average_sources"][STEPS.index(step)]
            expect(ref, sha256=checkpoint)
            expect(r, weights=job["average_weights"] if t == AVERAGE else ref["model"])
            if k in old:
                expect(old[k], checkpoint_sha256=checkpoint, **{x:r[x] for x in
                       ("run", "weights", "config", "evidence", "label", "parent")})
            if k in early and k in late:
                expect(early[k], checkpoint_sha256=checkpoint, **{x:r[x] for x in
                       ("run", "weights", "predictions_sha256", "layouts_sha256")})
            losses = {float(v[k]["ce"]) for v in metrics if k in v}
            check(len(losses) == 1, "recheck CE disagreement")
            result[k] = dict(arch=a, mode=m, method=AVERAGE if t == AVERAGE else "single",
                             step=step, adapter=plan["adapter"], ce=losses.pop(),
                             last_source_sha256=checkpoint, **{x:r[x] for x in
                             ("run","parent","artifact","weights","config","evidence","predictions_sha256")})
    check(all(len({r[f] for r in result.values()}) == 24 for f in ("run","weights","predictions_sha256")),
          "duplicate source")
    return result


def logits(rows, src):
    """Replay menu order, target and identity against the frozen recheck only."""
    d = ap.ts.run_dir(src["run"])
    path = d/"pred.jsonl"
    check(str(d) == src["artifact"] and path.resolve() == path and digest(path) == src["predictions_sha256"],
          "prediction path or digest")
    files = []
    order = ((i,row,f) for i,row in enumerate(rows) for f in SINGLES)
    z = {f:[] for f in SINGLES}
    for (i, row, f), p in zip(order, read_jsonl(path, files), strict=True):
        q = row["questions"][f]
        ids = [q["option_ids"][letter] for letter in q["letters"]]
        expect(p, run_id=d.name, panel=PANEL, index=i, layout_id=i, route=ROUTES[i%3], field=f,
               group_id=row["group_id"], object_id=row["object_id"], view_id=row["view_id"],
               support_view_ids=row["support_view_ids"][:1], question_id=q["question_id"], kq=64,
               kr=[16], kextra=0, adapter=src["adapter"], target=q["target"], option_order=ids,
               prompt_sha256=sha256(q["prompt"].encode()).hexdigest())
        check(len(p["logits"]) == len(ids), "menu size")
        z[f].append(p["logits"])
    expect(files[0], sha256=src["predictions_sha256"], rows=3*len(rows))
    return z


def menu(z, y, null):
    """Inputs 960/1056/1152/W by object by option. Mix *before* conditioning."""
    z = np.asarray(z, dtype=float)
    check(z.ndim == 3 and z.shape[:2] == (4, len(y)) and np.isfinite(z).all(), "logits")
    z = z - z.max(axis=-1, keepdims=True)
    logs = z - np.logaddexp.reduce(z, axis=-1, keepdims=True)
    peak = logs[:3].max(axis=0)
    mix = peak + np.log(np.exp(logs[:3]-peak).mean(axis=0))
    logs = np.concatenate((logs, mix[None]))
    ce = -logs[:, np.arange(len(y)), y]
    nonempty = np.arange(z.shape[-1]) != null[:, None]
    gate = np.where(y == null, ce, -np.logaddexp.reduce(np.where(nonempty, logs, -np.inf), axis=-1))
    check(np.isfinite(ce).all() and (ce >= gate-1e-12).all() and (gate >= -1e-12).all(), "loss split")
    tv = np.abs(np.exp(logs[[3,2]])-np.exp(mix)).sum(axis=-1)/2
    return ce, gate, tv


def trajectory(rows, refs):
    data = [logits(rows, r) for r in refs]
    parts = []
    for f in SINGLES:
        questions = [r["questions"][f] for r in rows]
        y = np.array([q["target"] for q in questions])
        empty = "No" if f == "vis" else NONE
        null = np.array([next(i for i,l in enumerate(q["letters"]) if q["option_ids"][l] == empty)
                         for q in questions])
        parts.append(menu([p[f] for p in data], y, null))
    ce, gate, tv = (np.stack(part, axis=-1) for part in zip(*parts))
    check(np.allclose(ce[:4].mean(axis=(1,2)), [r["ce"] for r in refs], rtol=0, atol=1e-12), "source CE")
    cond = ce-gate
    check(np.allclose(cond[:,:,0], 0, atol=1e-12), "visibility conditional loss")
    return dict(ce=ce.mean(-1), gate=gate.mean(-1), conditional=cond.mean(-1),
                type_conditional=cond[:,:,1], loc_conditional=cond[:,:,2]), tv.mean(-1)


def paired(arch, mode, losses, tv, visible, weights):
    metrics, contrasts = [], []
    for metric, x in losses.items():
        subgroup = metric in ("type_conditional", "loc_conditional")
        keep = visible if subgroup else np.ones(len(visible), bool)
        w = weights[:,keep]
        check((w.sum(1)>0).all(), "empty product draw")
        w /= w.sum(1,keepdims=True)
        x = x[:,keep]
        M, P, W, E = x[:3].mean(0), x[4], x[3], x[2]
        base = dict(arch=arch, mode=mode, metric=metric, subset="visible" if subgroup else "all", n=len(M))
        metrics.append(dict(base, M=M.mean(), P=P.mean(), W=W.mean(), E=E.mean()))
        changes = dict(members_minus_weight=M-W, weight_minus_probability=W-P, weight_minus_end=W-E,
                       probability_minus_end=P-E)
        if metric in ("ce", "gate"):
            check((M-P >= -1e-12).all(), "Jensen inequality")
            changes["jensen"] = M-P
        else:
            changes["members_minus_probability"] = M-P
        if metric == "ce":
            changes["half_margin"] = (M+P)/2-W
        for name, delta in changes.items():
            lo, hi = fc.ci(w @ delta)
            contrasts.append(dict(base, contrast=name, delta=delta.mean(), lo=lo, hi=hi, draws=len(w)))
    diff = tv[0]-tv[1]
    lo, hi = fc.ci(weights @ diff)
    distance = dict(arch=arch, mode=mode, n=len(diff), weight_to_probability=tv[0].mean(),
                    end_to_probability=tv[1].mean(), delta=diff.mean(), lo=lo, hi=hi, draws=len(weights))
    return metrics, contrasts, distance


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("large", "horizon", "average"):
        cli.add_argument("--"+name, nargs=2, metavar=("DIR","SHA256"), required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    out = args.out
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == "" and (fc.DRAWS, fc.SEED) == (2000, 20261228)
          and digest(EXP/"records/LATE-PREDICTIONS.md") == PLAN, "CPU or analysis plan")
    check(out.parent == ROOT/"scores" and out.resolve() == out and not out.exists(), "fresh score directory")
    start = stamp()
    disk()
    parents = [(Path(d), h) for d,h in (args.large, args.horizon, args.average)]
    jobs, trace = admit(*parents)
    refs = sources(*(d for d,_ in parents), jobs)
    rows, weights = lc.sc.cohort("recheck")
    states, _ = sr.panel(rows)
    tables = dict(sources=list(refs.values()), metrics=[], comparisons=[], distances=[])
    for a, m in CELLS:
        losses, tv = trajectory(rows, [refs[a,m,t] for t in KEYS])
        metrics, contrasts, distance = paired(a, m, losses, tv, states=="visible", weights)
        tables["metrics"].extend(metrics)
        tables["comparisons"].extend(contrasts)
        tables["distances"].append(distance)
    with TemporaryDirectory(dir=ROOT/"tmp") as tmp:
        d = Path(tmp)/"tables"
        d.mkdir()
        for name, items in tables.items():
            fc.save(d, name, items)
        new(d/"summary.json", dict(kind="score-only", version=VERSION, stage="recheck", run=out.name,
            start=start, end=stamp(), host=socket.gethostname(), cpus=sorted(os.sched_getaffinity(0)),
            command=sys.orig_argv, python=sys.version, numpy=np.__version__, gpu_hours=0,
            model=REVISION, dataset=REAL, env=ap.ts.ft.ENV, plan=PLAN, panel=LOCK[PANEL], input_trace=trace,
            parents=dict(large=args.large, horizon=args.horizon, average=args.average), steps=STEPS,
            objects=len(rows), products=24, draws=fc.DRAWS, seed=fc.SEED, query_tokens=64, reference_tokens=16,
            modules={**lc.modules(), **tp.modules(("late_predictions", "average_probe", "horizon_probe",
                     "scale_ranking", "tail_probe", "tail_seeds", "exposure_audit", "score_io")),
                     "test_late_predictions":digest(EXP/"tests/test_late_predictions.py")},
            outputs={p.name:digest(p) for p in d.iterdir()}))
        check(not out.exists(), "new output")
        d.rename(out)
    print(out, digest(out/"summary.json"))


if __name__ == "__main__":
    main()

"""A9b. Attribute CE and initialization disagreement on the accepted A9 recheck."""
import argparse
import gzip
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

from . import fit_choice as fc, fit_null as fn, fit_read as fr, seed_choice as sc
from .locks import digest
from .records import new, RUNS
from .score_io import check, NONE, read_jsonl, unique_keys

PANEL = sc.fp.HOLD["recheck"]
POLICIES = ("384", "old", "chosen")
MAIN = ("m512", "t320")
METRICS = (*fn.FIELDS, "conditional_per_question", "conditional_equal")
COLUMNS = (*(f"seed{s}" for s in sc.SEEDS), "mean", "mixture", "gap")
TOL = fn.TOL


def locked(args):
    """Require completed A9 tables, including their own link back to the A6 recheck."""
    hashes = {"a6": sc.A6_SHA, "a6_recheck": fn.RECHECK,
              "select": args.select_sha, "recheck": args.recheck_sha}
    for name, sha in hashes.items():
        path = sc.directory(getattr(args, name))/"summary.json"
        check(path.resolve() == path and digest(path) == sha, "summary digest "+name)
    choice = args.select/sc.RECEIPT
    chosen = sc.audit_receipt(choice)
    old = sc.rg.frozen(args.a6_recheck, "recheck")
    report = sc.read(args.recheck/"summary.json")
    outputs = report["outputs"]
    check(chosen["a6"] == str(args.a6) and
          fn.CHOICE == old["choice"] == chosen["a6_choices"] == report["a6"] and
          report["a6_recheck"] == fn.RECHECK and report["choice"] == digest(choice) and
          report["training"] == chosen["training_hash"] and report["modules"] == sc.modules() and
          report["version"] == sc.sp.VERSION and report["stage"] == "recheck" and
          report["seed"] == fc.SEED and report["draws"] == fc.DRAWS and
          set(outputs) == {"sources.csv", "metrics.csv", "comparisons.csv", "transfer.csv",
                           "endpoints.csv", "strata.csv"} and
          all((args.recheck/k).resolve() == args.recheck/k and digest(args.recheck/k) == h
              for k,h in outputs.items()), "A9 recheck evidence")
    return chosen, hashes


def sources(args, chosen):
    old = {r["label"]:r for r in sc.table(args.a6_recheck/"sources.csv")}
    weights = {tuple(k):h for *k,h in chosen["selected_weights"]}
    out = {}
    for r in sc.table(args.recheck/"sources.csv"):
        k = a,m,t,s = r["arch"], r["mode"], int(r["step"]), int(r["seed"])
        if s == 42:
            label = sc.fp.plan("recheck", *fc.key(a,m,t))["label"]
            check(all(r[f] == v for f,v in old[label].items()), "A6 source changed")
        else:
            label = sc.sp.plan("recheck", *k)["label"]
        check(k not in out and r["label"] == label and r["stage"] == "recheck" and
              r["checkpoint_sha256"] == weights[k], "recheck source")
        out[k] = r
    check(out.keys() == weights.keys() and len({v["run"] for v in out.values()}) == len(out),
          "recheck coverage")
    return out


def distribution(rows, answers, reference):
    """Replicate A6g and retain normalized log probabilities in frozen menu order."""
    parts, error = fn.decompose(rows, iter(answers), reference)
    logs = []
    for i in range(3):
        z = np.asarray([p["logits"] for p in answers[i::3]], float)
        z -= z.max(axis=1, keepdims=True)
        logs.append(z-np.logaddexp.reduce(z, axis=1, keepdims=True))
    return (parts, logs), error


def load_run(src, rows, locks, choice):
    d = RUNS/src["run"]
    check(d.resolve() == d and d.parent == RUNS and digest(d/"evidence.json") == src["evidence"]
          and digest(d/"config.json") == src["config"], "run provenance")
    cfg, evidence = fr.receipt(d, "eval")
    result = sc.read(d/"result.json")
    check(cfg["label"] == src["label"] and cfg["fit_choice"] == str(choice)
          and cfg["fit_choice_sha256"] == digest(choice) and cfg["panels"] == [PANEL]
          and cfg["init_sha256"] == src["checkpoint_sha256"] and result["weights"] == src["weights"]
          and result["checkpoint"] == int(src["step"]), "recheck assignment")
    files = []
    answers = list(read_jsonl(d/"pred.jsonl", files))
    check(files[0]["sha256"] == evidence["pred.jsonl"]["sha256"]
          and len(answers) == 3*len(rows), "prediction evidence")
    values = []
    with gzip.open(d/"layouts.jsonl.gz", "rt") as stream:
        for i,(row,line) in enumerate(zip(rows, stream, strict=True)):
            layout = json.loads(line, object_pairs_hook=unique_keys)
            fr.stable(locks, row["view_id"], fr.sha(layout))
            values.append(fr.triplet(d, cfg, row, PANEL, i, i, layout, answers[i*3:i*3+3]))
    reference = {k:np.array([v[k] for v in values]) for k in ("ce","type_ce","loc_ce","vis_ce")}
    data, error = distribution(rows, answers, reference)
    return data, dict(src, prediction_sha256=files[0]["sha256"], predictions=len(answers),
                      max_error=error)


def logmean(x):
    return np.logaddexp.reduce(x, axis=0)-np.log(len(x))


def mixture(rows, seeds):
    """Per item and field: mix full menus, then split. Conditional mixing need not commute."""
    check(len(seeds) == len(sc.SEEDS), "initialization count")
    x = np.stack([v[0] for v in seeds])
    visible = np.array([r["visibility"] == "visible" for r in rows])
    n = len(rows)
    check(x.shape == (len(sc.SEEDS), n, len(fn.FIELDS)), "seed alignment")
    pooled = np.zeros((n, len(fn.FIELDS)))
    js = np.zeros(n)
    truth = []
    for i,name in enumerate(fr.SINGLES):
        laws = np.stack([v[1][i] for v in seeds])
        logp = logmean(laws)
        check(np.isfinite(laws).all() and np.max(abs(np.logaddexp.reduce(laws, axis=2))) <= TOL,
              "menu probabilities")
        js += (np.exp(laws)*(laws-logp)).sum(axis=2).mean(axis=0)/3
        questions = [r["questions"][name] for r in rows]
        y = [q["target"] for q in questions]
        ce = -logp[np.arange(n), y]
        truth.append(ce)
        gate = ce.copy()
        if i:
            null = [[q["option_ids"][k] for k in q["letters"]].index(NONE) for q in questions]
            active = logp.copy()
            active[np.arange(n), null] = -np.inf
            gate[visible] = -np.logaddexp.reduce(active[visible], axis=1)
            pooled[:,i+2] = (ce-gate)/3
        pooled[:,i] = gate/3
        single = 3*(x[:,:,i]+(x[:,:,i+2] if i else 0))
        check(np.max(abs(single+laws[:,np.arange(n),y])) <= TOL and
              np.max(abs(ce+logmean(-single))) <= TOL and
              np.max(abs(gate+logmean(-3*x[:,:,i]))) <= TOL and
              np.min(single.mean(axis=0)-ce) >= -TOL, "field CE identity")
    pooled[:,5] = pooled[:,:3].sum(axis=1)
    pooled[:,6] = pooled[:,3:5].sum(axis=1)
    pooled[:,7] = np.mean(truth, axis=0)
    both = np.concatenate((x, pooled[None]))
    # Alternative visible attribute diagnostic: equal weights *after* deleting null.
    equal = -logmean(-3*x[:,:,3:5]).mean(axis=1)
    mean = x.mean(axis=0)
    gap = mean-pooled
    check(np.isfinite(both).all() and np.min(both) >= -TOL and
          np.max(abs(gap[:,5]+gap[:,6]-gap[:,7])) <= TOL and
          np.max(abs(both[:,:,:5].sum(axis=2)-both[:,:,7])) <= TOL and
          np.max(abs(both[:,:,5]+both[:,:,6]-both[:,:,7])) <= TOL and
          np.min(gap[:,[0,1,2,5,7]]) >= -TOL and np.min(1.5*mean[:,6]-equal) >= -TOL and
          np.min(js) >= -TOL and np.max(js) <= np.log(len(seeds))+TOL, "mixture identities")
    seed_values = np.concatenate((x, np.repeat(x[:,:,6:7]*1.5, 2, axis=2)), axis=2)
    mixed = np.column_stack((pooled, pooled[:,6]*1.5, equal))
    avg = seed_values.mean(axis=0)
    values = np.stack((*seed_values, avg, mixed, avg-mixed), axis=-1)
    # Each row remains one physical object for every comparison and product draw.
    return np.column_stack((values.reshape(n,-1), js))


def comparisons(v):
    interactions = {}
    for policy in POLICIES:
        changes = {}
        for a in MAIN:
            changes[a] = v[a,"original",policy]-v[a,"repeat",policy]
            yield a, "original_minus_repeat", policy, changes[a]
        interactions[policy] = changes["t320"]-changes["m512"]
        yield "interaction", "original_minus_repeat", policy, interactions[policy]
    for z in ("old", "chosen"):
        name = "384_minus_"+z
        yield "interaction", name, "original_minus_repeat", interactions["384"]-interactions[z]
        for a in (*MAIN, "m1536"):
            yield a, name, "repeat", v[a,"repeat","384"]-v[a,"repeat",z]
        if z == "chosen":
            for a in MAIN:
                yield a, name, "original", v[a,"original","384"]-v[a,"original",z]


def summarize(values, states, weights):
    for subset in ("all", "visible", "normal", "invisible"):
        keep = np.ones(len(states), bool) if subset == "all" else states == subset
        w = weights[:,keep]
        den = w.sum(axis=1, keepdims=True)
        check(keep.any() and np.all(den > 0), "empty product draw")
        block = values[keep]
        draws = (w/den)@block
        lo,hi = np.quantile(draws, [.025,.975], axis=0)
        summary = np.stack((block.mean(axis=0), lo, hi))
        stats = summary[:,:-1].reshape(3,len(METRICS),len(COLUMNS))
        for i,metric in enumerate(METRICS):
            if metric.startswith("conditional") and subset != "visible":
                continue
            record = dict(subset=subset, metric=metric, n=int(keep.sum()), draws=len(w))
            for j,col in enumerate(COLUMNS):
                record[col],record[col+"_lo"],record[col+"_hi"] = stats[:,i,j]
            means = stats[0,i,:len(sc.SEEDS)]
            record.update(seed_min=means.min(), seed_max=means.max())
            for j,col in enumerate(("js", "js_lo", "js_hi")):
                record[col] = summary[j,-1] if metric == "ce" else None
            # Paired evidence for whether the Jensen term or the mixed CE changes more.
            # Conditional CE after a full-menu mixture has a signed remainder, so exclude it.
            balance = lower = upper = None
            if metric in ("ce", "binary", "conditional_equal"):
                g,m = (i*len(COLUMNS)+COLUMNS.index(key) for key in ("gap","mixture"))
                balance = record["gap"]-record["mixture"]
                lower,upper = fc.ci(draws[:,g]-draws[:,m])
            record.update(gap_minus_mixture=balance, gap_minus_mixture_lo=lower,
                          gap_minus_mixture_hi=upper)
            yield record


def analyze(rows, weights, decisions, data):
    cells = sc.endpoints(decisions)
    states = np.asarray([r["visibility"] for r in rows])
    values, points, effects = {}, [], []
    for a,m,z in sorted({k[:3] for k in cells if k[2] in POLICIES and
                         (k[0] in MAIN or k[1] == "repeat")}):
        keys = [cells[a,m,z,s] for s in sc.SEEDS]
        val = values[a,m,z] = mixture(rows, [data[k] for k in keys])
        steps = "/".join(str(k[2]) for k in keys)
        points.extend(dict(arch=a, mode=m, policy=z, steps=steps, **r)
                      for r in summarize(val, states, weights))
    for a,c,z,val in comparisons(values):
        effects.extend(dict(arch=a, contrast=c, policy=z, **r)
                       for r in summarize(val, states, weights))
    return points, effects


def reconcile(effects, reference):
    """Match all shared A9 total CE differences and paired quantiles."""
    lookup = {(r["arch"],r["contrast"],r["policy"],str(r["seed"])):r for r in reference
              if r["metric"] == "ce" and r["subset"] == "all"}
    errors = []
    for r in effects:
        if r["metric"] != "ce" or r["subset"] != "all" or r["policy"] == "original_minus_repeat":
            continue
        for s,col in zip((*sc.SEEDS,"mean"), COLUMNS[:4], strict=True):
            ref = lookup[r["arch"],r["contrast"],r["policy"],str(s)]
            for key,other in ((col,"delta"),(col+"_lo","lo"),(col+"_hi","hi"),
                              ("seed_min","seed_min"),("seed_max","seed_max")):
                errors.append(abs(r[key]-float(ref[other])))
    check(errors and np.isfinite(errors).all() and max(errors) <= TOL, "A9 CE drift")
    return dict(checked=len(errors)//5, max_error=float(max(errors)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("a6", "a6-recheck", "select", "recheck", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    for name in ("select-sha", "recheck-sha"):
        p.add_argument("--"+name, required=True)
    args = p.parse_args()
    started = time.monotonic()
    d = sc.directory(args.out)
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == "" and not d.exists(), "fresh CPU output")
    chosen, hashes = locked(args)
    index = sources(args, chosen)
    rows,h = fr.manifest(PANEL)
    products = [r["category"] for r in rows]
    check(h == sc.fp.LOCK[PANEL] and len(rows) == len({r["group_id"] for r in rows}) == 576 and
          len(set(products)) == 24, "recheck panel")
    locks, data, audit = {}, {}, []
    cells = sc.endpoints(chosen["decisions"])
    keys = {v for (a,m,z,_),v in cells.items() if z in POLICIES and (a in MAIN or m == "repeat")}
    for k in sorted(keys):
        choice = args.a6/"choices.json" if k[-1] == 42 else args.select/sc.RECEIPT
        data[k],row = load_run(index[k], rows, locks, choice)
        audit.append(row)
        print(row["label"], row["run"], row["max_error"], flush=True)
    points, effects = analyze(rows, fc.product_matrix(products), chosen["decisions"], data)
    matched = reconcile(effects, sc.table(args.recheck/"comparisons.csv"))
    d.mkdir()
    for name,table in (("sources",audit), ("points",points), ("effects",effects)):
        fc.save(d, name, table)
    new(d/"summary.json", dict(stage="A9b", command=sys.orig_argv, inputs=hashes, panel=h,
        choice=digest(args.select/sc.RECEIPT), training=chosen["training_hash"], seeds=sc.SEEDS,
        n=len(rows), products=len(set(products)), draws=fc.DRAWS, seed=fc.SEED, tolerance=TOL,
        matched=matched, max_error=max(r["max_error"] for r in audit), gpu_hours=0,
        host=socket.gethostname(), cpus=sorted(os.sched_getaffinity(0)), elapsed=time.monotonic()-started,
        python=sys.version, numpy=np.__version__, modules=dict(sc.modules(), fit_null=digest(fn.__file__),
        seed_uncertainty=digest(__file__)), outputs={f.name:digest(f) for f in d.iterdir()}))
    print(d, digest(d/"summary.json"))


if __name__ == "__main__":
    main()

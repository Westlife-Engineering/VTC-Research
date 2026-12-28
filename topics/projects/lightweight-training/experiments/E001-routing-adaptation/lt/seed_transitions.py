"""A9d. Recurrence of paired native answer changes across three initializations."""
import argparse
from collections import Counter
from pathlib import Path
import os
import socket
import sys
import time

import numpy as np

from . import fit_choice as fc, fit_read as fr, seed_choice as sc, seed_uncertainty as su
from .locks import digest
from .records import REGISTER, RUNS, new
from .score_io import check, read_jsonl

PLAN = Path(__file__).resolve().parents[1]/"records/SEED-TRANSITIONS.md"
PLAN_SHA = "1fa7425f3ab1b24de6090059832f0d6243f050024a6af9290e4e01b25e1e12d3"
POLICIES = ("384", "chosen")
METRICS = (("singles", "visible"), ("vis_alarm", "visible"),
           ("vis_alarm", "normal"), ("vis_alarm", "invisible"))
CONTRAST = "original_minus_repeat"


def native(rows, answers):
    """Use the actual first symbol, including out-of-menu predictions."""
    check(len(answers) == len(rows)*3, "triplet coverage")
    singles, alarms = [], []
    for i,row in enumerate(rows):
        hits = []
        for f,p in zip(fr.SINGLES, answers[3*i:3*i+3], strict=True):
            q = row["questions"][f]
            check((p["group_id"],p["view_id"],p["field"],p["question_id"]) ==
                  (row["group_id"],row["view_id"],f,q["question_id"]), "prediction alignment")
            hits.append(p["pred"] == q["answer"])
            if f == "vis":
                alarms.append(p["pred"] in q["letters"] and q["option_ids"][p["pred"]] == "Yes")
        singles.append(all(hits))
    return dict(singles=np.array(singles, float), vis_alarm=np.array(alarms, float))


def load_run(src, rows, locks, choice):
    # Reuse the A9b receipt, manifest, layout, first-token and menu checks. Bind
    # the native fields to that same byte stream instead of inferring from logits.
    _,audit = su.load_run(src, rows, locks, choice)
    d = RUNS/src["run"]
    files = []
    answers = list(read_jsonl(d/"pred.jsonl", files))
    check(files[0]["sha256"] == audit["prediction_sha256"], "native prediction digest")
    cfg,evidence = fr.receipt(d, "eval")
    check(cfg["source_hash"] == src["source_hash"] and Path(cfg["init"]).parent.name == src["parent"],
          "source or parent")
    return native(rows, answers), dict(audit, register_sha256=digest(REGISTER/(d.name+".json")),
        layout_sha256=evidence["layouts.jsonl.gz"]["sha256"], choice_sha256=cfg["fit_choice_sha256"])


def events(up, down):
    return {**{f"up{i}": up == i for i in range(4)},
            **{f"down{i}": down == i for i in range(4)},
            "changed": up+down > 0, "conflict": (up > 0) & (down > 0),
            "repeat_up": (up >= 2) & (down == 0), "repeat_down": (down >= 2) & (up == 0)}


def shuffled(delta):
    """Exact probability on (up count, down count) for one object in a product."""
    check(delta.ndim == 2 and len(delta) == 3 and delta.shape[1] > 0 and
          np.isin(delta, (-1,0,1)).all(), "three paired binary contrasts")
    law = np.ones((1,1))
    for seed in delta:
        # Permute intact pairs. Both unchanged cells have zero increment.
        p = np.zeros((len(law)+1,)*2)
        p[:-1,:-1] += law*np.mean(seed == 0)
        p[1:,:-1] += law*np.mean(seed > 0)
        p[:-1,1:] += law*np.mean(seed < 0)
        law = p
    check(abs(law.sum()-1) <= su.TOL, "conditional mass")
    return law


def recurrence(delta, products, weights):
    """Observed and conditional probabilities on the same product draws."""
    up,down = (delta > 0).sum(axis=0), (delta < 0).sum(axis=0)
    flags = events(up,down)
    masks = events(*np.indices((4,4)))
    actual = np.column_stack(list(flags.values()))
    expected = np.empty(actual.shape)
    for product in np.unique(products):
        keep = products == product
        law = shuffled(delta[:,keep])
        expected[keep] = [law[mask].sum() for mask in masks.values()]
    counts = {name:int(flag.sum()) for name,flag in flags.items()}
    n = len(products)
    for direction,sign in (("up",1), ("down",-1)):
        freq = [counts[f"{direction}{i}"] for i in range(4)]
        check(sum(freq) == n and sum(i*c for i,c in enumerate(freq)) == (delta == sign).sum(),
              "transition frequency")
    check(counts["changed"] == 2*n-counts["up0"]-counts["down0"]-counts["conflict"],
          "transition union")
    excess = actual-expected
    bounds = np.quantile(weights@excess, [.025,.975], axis=0)
    overlap = []
    for i,(name,count) in enumerate(counts.items()):
        exp = float(expected[:,i].sum())
        overlap.append(dict(event=name, observed=count, expected=exp, excess=count-exp,
                            excess_rate=(count-exp)/n, lo=bounds[0,i], hi=bounds[1,i]))
    return counts, overlap


def paired(meta, before, after, steps, weights):
    delta = after-before
    means = delta.mean(axis=1)
    for i,s in enumerate((*sc.SEEDS, "mean")):
        def summarize(x):
            return x.mean(axis=0) if s == "mean" else x[i]

        def count(mask):
            return float(summarize(mask).sum()) if s == "mean" else int(mask[i].sum())

        change = summarize(delta)
        up,down = count(delta > 0),count(delta < 0)
        n00,n11 = count((before+after) == 0),count((before+after) == 2)
        check(abs(n00+n11+up+down-meta["n"]) <= su.TOL and
              abs((up-down)/meta["n"]-change.mean()) <= su.TOL, "paired counts")
        lo,hi = fc.ci(weights@change)
        yield dict(meta, seed=s, repeat_step=steps["repeat"][i] if s != "mean" else None,
                   original_step=steps["original"][i] if s != "mean" else None,
                   before=summarize(before).mean(), after=summarize(after).mean(),
                   delta=change.mean(), lo=lo, hi=hi, seed_min=means.min(), seed_max=means.max(),
                   n00=n00, up=up, down=down, n11=n11, net=up-down, switches=up+down)


def analyze(rows, cells, data, weights):
    products = np.array([r["category"] for r in rows])
    states = np.array([r["visibility"] for r in rows])
    pairs,transitions,overlap = [],[],[]
    for arch in su.MAIN:
        for policy in POLICIES:
            keys = {m:[cells[arch,m,policy,s] for s in sc.SEEDS] for m in sc.MODES}
            steps = {m:[k[2] for k in group] for m,group in keys.items()}
            for metric,subset in METRICS:
                keep = states == subset
                w = weights[:,keep]
                check(keep.any() and (w.sum(axis=1) > 0).all(), "empty product draw")
                w = w/w.sum(axis=1, keepdims=True)
                before,after = (np.stack([data[k][metric][keep] for k in keys[m]]).astype(float)
                                for m in ("repeat","original"))
                check(np.isin(before,[0,1]).all() and np.isin(after,[0,1]).all(), "nonbinary metric")
                meta = dict(arch=arch, contrast=CONTRAST, policy=policy, metric=metric, subset=subset,
                            n=int(keep.sum()), draws=len(w))
                pairs.extend(paired(meta, before, after, steps, w))
                mean = pairs[-1]
                counts,stats = recurrence(after-before, products[keep], w)
                transitions.append(dict(meta, mean_net=mean["net"], mean_switches=mean["switches"],
                                        delta=mean["delta"], lo=mean["lo"], hi=mean["hi"], **counts))
                overlap.extend(dict(meta, **r) for r in stats)
    return pairs,transitions,overlap


def reconcile(pairs, reference):
    """Reproduce A9 paired differences, seed ranges, counts and product intervals."""
    def key(r):
        return r["arch"],r["contrast"],r["policy"],r["metric"],r["subset"],str(r["seed"])

    wanted = {key(r) for r in pairs}
    rows = [r for r in reference if key(r) in wanted]
    lookup = {key(r):r for r in rows}
    check(len(wanted) == len(pairs) == len(lookup) == len(rows) == 64, "A9 comparison coverage")
    errors = []
    for r in pairs:
        ref = lookup[key(r)]
        counts = ("n","draws") if r["seed"] == "mean" else ("n","draws","up","down")
        check(all(r[k] == int(ref[k]) for k in counts), "A9 count drift")
        errors.extend(abs(r[k]-float(ref[k])) for k in
                      ("before","after","delta","lo","hi","seed_min","seed_max"))
    check(np.isfinite(errors).all() and max(errors) <= su.TOL, "A9 paired rate drift")
    return dict(checked=len(pairs), max_error=float(max(errors)))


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
    d.mkdir()
    check(digest(PLAN) == PLAN_SHA and sc.SEEDS == (42,17,2026) and su.MAIN == ("m512","t320"),
          "A9d preregistration")
    chosen,hashes = su.locked(args)
    index = su.sources(args, chosen)
    cells = sc.endpoints(chosen["decisions"])
    rows,h = fr.manifest(su.PANEL)
    products = [r["category"] for r in rows]
    check(h == sc.fp.LOCK[su.PANEL] and len(rows) == len({r["group_id"] for r in rows}) ==
          len({r["view_id"] for r in rows}) == 576 and len(set(products)) == 24 and
          Counter(r["visibility"] for r in rows) == Counter(visible=288, normal=144, invisible=144),
          "recheck panel")
    keys = {k for (a,m,z,s),k in cells.items() if a in su.MAIN and z in POLICIES}
    locks,data,audit = {},{},[]
    for k in sorted(keys):
        choice = args.a6/"choices.json" if k[-1] == 42 else args.select/sc.RECEIPT
        data[k],src = load_run(index[k], rows, locks, choice)
        audit.append(src)
        print(src["label"], src["run"], flush=True)
    tables = analyze(rows, cells, data, fc.product_matrix(products))
    matched = reconcile(tables[0], sc.table(args.recheck/"comparisons.csv"))
    for name,table in zip(("sources","pairs","transitions","overlap"), [audit,*tables], strict=True):
        fc.save(d, name, table)
    new(d/"summary.json", dict(stage="A9d", command=sys.orig_argv, inputs=hashes, panel=h,
        preregistration=PLAN_SHA, choice=digest(args.select/sc.RECEIPT), training=chosen["training_hash"],
        seeds=sc.SEEDS, n=len(rows), products=len(set(products)), draws=fc.DRAWS, seed=fc.SEED,
        policies=POLICIES, architectures=su.MAIN, endpoints=len(audit), matched=matched, tolerance=su.TOL,
        max_ce_error=max(r["max_error"] for r in audit), gpu_hours=0, host=socket.gethostname(),
        cpus=sorted(os.sched_getaffinity(0)), elapsed=time.monotonic()-started, python=sys.version,
        numpy=np.__version__, modules=dict(sc.modules(), fit_null=digest(su.fn.__file__),
        seed_uncertainty=digest(su.__file__), seed_transitions=digest(__file__)),
        outputs={f.name:digest(f) for f in d.iterdir()}))
    print(d, digest(d/"summary.json"))


if __name__ == "__main__":
    main()

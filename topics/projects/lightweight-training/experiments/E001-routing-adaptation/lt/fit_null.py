"""A6g. Exact decomposition of menu CE on the accepted A6 recheck."""
import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np

from . import fit_choice as fc, fit_recall as fr
from .fit_read import receipt
from .locks import ROOT, digest
from .records import new
from .score_io import NONE, check, read_jsonl

CHOICE = "f7f9bb6acc69705edb54e04456c686bf4b4d6d7fcf07884b714198ebfc70c3d0"
RECHECK = "7348a6d3b1c975ba302c829ed47e73359c1da035b66974feda2ea48d88f49053"
PARTS = ("vis", "type_binary", "loc_binary", "type_specific", "loc_specific")
FIELDS = PARTS + ("binary", "specific", "ce")
TOL = 1e-12


def factor(ids, logits, target, visible):
    """Return CE of the correct binary event and its conditional contribution."""
    z = np.asarray(logits, dtype=float)
    check(z.shape == (len(ids),) and len(set(ids)) == len(ids) > 1 and NONE in ids
          and np.isfinite(z).all() and 0 <= target < len(ids)
          and (ids[target] != NONE) == visible, "invalid null menu or truth")
    null = ids.index(NONE)
    # Center within non-null items even when the null option dominates.
    active = np.delete(z, null)
    top = active.max()
    logsum = np.logaddexp.reduce(active-top)
    margin = (top-z[null])+logsum
    binary = np.logaddexp(0., -margin if visible else margin)
    return binary, (top-z[target])+logsum if visible else 0.


def decompose(rows, answers, data):
    """Second pass over the verified source, with row and digest agreement."""
    parts, errors = [], []
    for row in rows:
        visible = row["visibility"] == "visible"
        record = {}
        for name in ("vis", "type", "loc"):
            q, p = row["questions"][name], next(answers)
            ids = [q["option_ids"][letter] for letter in q["letters"]]
            check(p["question_id"] == q["question_id"] and p["field"] == name
                  and p["option_order"] == ids and p["target"] == q["target"], "misaligned prediction")
            if name == "vis":
                check((ids[q["target"]] == "Yes") == visible, "visibility truth")
                z = np.asarray(p["logits"], dtype=float)
                record[name] = np.logaddexp.reduce(z-z[q["target"]])
            else:
                record[name+"_binary"], record[name+"_specific"] = factor(
                    ids, p["logits"], q["target"], visible)
        parts.append([record[k] for k in PARTS])
    check(next(answers, None) is None, "trailing predictions")
    x = np.array(parts)
    for name, value in (("vis_ce", x[:, 0]), ("type_ce", x[:, 1]+x[:, 3]),
                        ("loc_ce", x[:, 2]+x[:, 4]), ("ce", x.sum(1)/3)):
        check(data[name].shape == value.shape, "wrong reference length")
        errors.append(float(np.max(np.abs(data[name]-value))))
    check(np.isfinite(errors).all() and max(errors) <= TOL, "item CE identity")
    return np.column_stack([x, x[:, :3].sum(1), x[:, 3:].sum(1), x.sum(1)])/3, max(errors)


def estimates(x, y, w):
    """Rows of each output are the point and its paired product draws."""
    out = {}
    for name in ("all", "visible", "normal", "invisible"):
        idx = np.ones(len(y), bool) if name == "all" else y == name
        weights = w[:, idx].astype(float)
        den = weights.sum(1, keepdims=True)
        check(idx.any() and np.all(den > 0), "empty subgroup")
        m = (weights @ x[idx])/den
        check(np.allclose(m[:, :5].sum(1), m[:, 7], rtol=0, atol=TOL)
              and np.allclose(m[:, 5]+m[:, 6], m[:, 7], rtol=0, atol=TOL), "draw CE identity")
        for i, field in enumerate(FIELDS):
            out[name, field] = m[:, i]
        if name == "visible":
            out[name, "conditional_per_question"] = m[:, 6]*1.5
    return out


def comparisons(chosen):
    for policy in ("384", "selected"):
        pairs = {}
        for a in fc.ARCHES:
            orig, rep = pairs[a] = tuple(fc.key(a, phase, 384 if policy == "384" else chosen[a, phase])
                                         for phase in ("original", "repeat"))
            yield policy, a, "original_minus_repeat", (orig, rep)
        yield policy, "t320", "relative_to_m512", (*pairs["t320"], *pairs["m512"])
    for after, before in ((384, 192), (192, 96)):
        yield "repeat", "m1536", f"{after}_minus_{before}", tuple(
            fc.key("m1536", "repeat", s) for s in (after, before))


def effects(stats, chosen):
    for policy, arch, contrast, keys in comparisons(chosen):
        for subset, metric in stats[keys[0]]:
            values = [stats[k][subset, metric] for k in keys]
            diff = values[0]-values[1]
            if len(values) == 4:
                diff -= values[2]-values[3]
            lo, hi, draws = fr.interval(diff)
            yield dict(policy=policy, arch=arch, contrast=contrast, steps="/".join(str(k[2]) for k in keys),
                       subset=subset, metric=metric, delta=diff[0], lo=lo, hi=hi, draws=draws)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("--choice", "--recheck", "--out"):
        ap.add_argument(flag, type=Path, required=True)
    args = ap.parse_args()
    started = time.monotonic()
    d = args.out
    check(d.parent == ROOT/"scores" and d.name.startswith("fit-null-") and not d.exists(), "fresh output")
    check(digest(args.choice) == CHOICE and digest(args.recheck) == RECHECK, "A6g input receipts")
    chosen, keys, sources = fr.frozen(args.choice, args.recheck)
    rows, h = fc.manifest(fr.PANEL)
    check(h == fr.LOCK[fr.PANEL] and len(keys) == 20, "panel lock")
    y = np.array([r["visibility"] for r in rows])
    w = fr.product_counts([r["category"] for r in rows])
    stats, locks, points, audit = {}, {}, [], []
    for k, src in zip(keys, sources, strict=True):
        run = ROOT/"runs"/src["run"]
        data, meta = fc.parse(run, "recheck", *k, locks, args.choice)
        check({q:str(v) for q,v in meta.items()} == src, "source changed")
        files = []
        x, err = decompose(rows, read_jsonl(run/"pred.jsonl", files), data[fr.PANEL])
        pred = files[0]
        check(pred["sha256"] == receipt(run, "eval")[1]["pred.jsonl"]["sha256"], "prediction changed")
        audit.append(dict(**src, predictions=pred["rows"], prediction_sha256=pred["sha256"], max_error=err))
        stats[k] = estimates(x, y, w)
        for (subset, metric), value in stats[k].items():
            n = len(y) if subset == "all" else int((y == subset).sum())
            points.append(dict(arch=k[0], phase=k[1], step=k[2], subset=subset, n=n,
                               metric=metric, mean=value[0]))
        print(src["label"], src["run"], err, flush=True)
    table = list(effects(stats, chosen))
    # Match the original decomposition-free analysis, including bootstrap quantiles.
    reference = Path(__file__).resolve().parents[1]/"results/fit_exposure.csv"
    with reference.open() as stream:
        old = {(r["policy"], r["arch"], r["contrast"], r["subset"]): r for r in csv.DictReader(stream)
               if r["metric"] == "ce" and r["mode"] == "raw"}
    matched = 0
    for r in table:
        if r["metric"] == "ce" and r["policy"] != "repeat":
            ref = old[r["policy"], r["arch"], r["contrast"], r["subset"]]
            check(all(abs(float(ref[c])-r[c]) <= TOL for c in ("delta","lo","hi","draws")), "A6f CE drift")
            matched += 1
    check(matched == 40, "reference coverage")
    d.mkdir()
    for name, items in (("points", points), ("effects", table), ("sources", audit)):
        fc.save(d, name, items)
    new(d/"summary.json", dict(stage="A6g", version=fc.VERSION, command=sys.orig_argv,
        choice=CHOICE, recheck=RECHECK, panel=h, seed=fc.SEED, draws=fc.DRAWS,
        max_error=max(r["max_error"] for r in audit), tolerance=TOL,
        reference=digest(reference), matched=matched, elapsed=time.monotonic()-started,
        python=sys.version, numpy=np.__version__,
        modules={m:digest(Path(__file__).with_name(m+".py"))
                 for m in ("fit_null", "fit_recall", "fit_choice", "fit_read", "fit_probe", "score_io")},
        outputs={p.name:digest(p) for p in sorted(d.glob("*.csv"))}))
    print(d, digest(d/"summary.json"))


if __name__ == "__main__":
    main()

"""DScale9r。核验 DScale9 复查后，仅分解两臂 672 步的可见性排序。"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import socket
import sys

import numpy as np

from . import balance_choice as bc, balance_fork as bf, fit_choice as fc, scale_ranking as sr
from .locks import ROOT, REAL, REVISION, digest, disk
from .records import EXP, new, stamp
from .score_io import check

PLAN = "b2654ce149dda21c9daa539ce81e9a11331309a265d5748fea23a43ea32eba70"
ALGORITHM = "c1c0003ff55c1cbe1d74a5d5f03ee0fd485b7adfd4eebed021e4067f16af6c92"
OUTPUTS = {"branches.json", "sources.csv", "metrics.csv", "cost.csv", "comparisons.csv"}


def prereg():
    check(digest(EXP/"records/BALANCE-RANKING.md") == PLAN and digest(sr.__file__) == ALGORITHM
          and bc.MODES == ("matched", "random") and bc.NETS == ("m512", "t320")
          and bc.FIXED == (672,) and (fc.SEED, fc.DRAWS) == (20261228, 2000), "DScale9r plan")


def mix(rows, old):
    """旧指在 384 步前缀中出现过的工件。空组的可见率无定义。"""
    out = {}
    for label, known in (("all", None), ("new", False), ("old", True)):
        counts = Counter(r["visibility"] for r in rows if known is None or (r["group_id"] in old) == known)
        n = sum(counts.values())
        check(set(counts) <= set(bf.STATES), "training states")
        out[label+"_n"] = n
        for state in bf.STATES:
            out[label+"_"+state] = counts[state]
        out[label+"_rate"] = counts["visible"]/n if n else None
    out["old_minus_new"] = (out["old_rate"]-out["new_rate"]
                            if out["old_n"] and out["new_n"] else None)
    return out


def composition(products):
    hashes = bc.PROBE.prereg()
    prefix = bf.sf.manifest(bf.path_for(bf.PREFIX), bf.fit.LOCKS[bf.PREFIX], 3072)
    fresh, _ = bf.sources(prefix)
    arms = {m:bf.sf.manifest(bf.path_for(p), hashes[p], 2304)
            for m, p in zip(bc.MODES, bf.PANELS, strict=True)}
    proof = bf.paired(prefix, fresh, arms["matched"], arms["random"])
    check((proof["new_objects"], proof["shared_objects"], proof["common_replays"]) == (1682, 622, 275)
          and products == {r["category"] for r in prefix}, "training panels")
    old = {r["group_id"] for r in prefix}
    out = []
    for start, end in ((385, 480), (481, 576), (577, 672), (385, 672)):
        span = slice((start-385)*8, (end-384)*8)
        for product in sorted(products):
            for mode, rows in arms.items():
                item = mix([r for r in rows[span] if r["category"] == product], old)
                check(item["all_n"] == (end-start+1)//3 and
                      (mode != "matched" or item["all_rate"] == .5), "window coverage")
                out.append(dict(product=product, mode=mode, start=start, end=end, **item))
    return out


def verify_parent(choice, d, sha):
    check(d.parent == ROOT/"scores" and d.resolve() == d and d != choice.parent
          and (d/"summary.json").resolve() == d/"summary.json" and digest(d/"summary.json") == sha,
          "recheck path or digest")
    report = bc.read(d/"summary.json")
    check(report["stage"] == "recheck" and report["version"] == bc.PROBE.VERSION
          and (report["seed"], report["draws"]) == (fc.SEED, fc.DRAWS)
          and report["modules"] == bc.modules() and set(report["outputs"]) == OUTPUTS
          and all((d/k).resolve() == d/k and digest(d/k) == h for k, h in report["outputs"].items())
          and report["choice"] == digest(choice), "DScale9 recheck proof")
    receipt = bc.audit_receipt(choice)
    check(receipt["a6_choices"] == report["a6"] and receipt["branches"] == report["outputs"]["branches.json"],
          "selection and recheck mismatch")
    a6 = Path(receipt["a6"])
    audits, points, _ = bc.branches(bc.locked_a6(a6))
    check(json.loads(json.dumps(audits)) == bc.read(d/"branches.json"), "DScale9 training chain")
    data, sources, _, _ = bc.collect(a6, points, {}, choice)
    expected = {(a, m, t):h for a, m, t, h in receipt["selected_weights"]}
    check(len(sources) == len(expected) and bc.weights_of(sources) == expected
          and set(data) == set(expected), "DScale9 recheck weights")
    rows, weights = bc.cohort("recheck")
    return data, sources, rows, weights


def estimate(arch, group, left, right):
    for scope, x in left.items():
        row = dict(arch=arch, negatives=group, scope=scope, step=672)
        for name, values in (("matched", x), ("random", right[scope]), ("delta", x-right[scope])):
            row[name] = float(values[0])
            row[name+"_lo"], row[name+"_hi"] = fc.ci(values[1:])
        yield row


def analyze(data, rows, weights):
    states, products = sr.panel(rows)
    pos = states == "visible"
    counts = np.rint(24*fc.product_matrix(np.arange(24), len(weights)))
    reps = np.vstack((np.ones(24), counts))
    check(np.array_equal(counts[:, products]/576, weights), "paired product draws")
    records, effects = [], []
    for arch in bc.NETS:
        scores = {g:{} for g in sr.NEGATIVES}
        for mode in bc.MODES:
            z = np.asarray(data[arch, mode, 672]["vis_score"], float)
            matrices = {}
            for group in sr.NEGATIVES:
                neg = ~pos if group == "both" else states == group
                block = sr.pair_counts(products, pos, neg, z)
                matrices[group] = block
                records.extend(sr.observations(arch, mode, 672, group, *block))
                values = sr.resampled(*block, reps)
                keep = pos | neg
                check(abs(fc.auroc(pos[keep], z[keep])-values["all"][0]) < 1e-14, "subset AUROC")
                scores[group][mode] = values
            check(all(np.array_equal(a+b, c) for a, b, c in zip(
                matrices["normal"], matrices["invisible"], matrices["both"], strict=True)),
                "negative partition")
            check(np.allclose(scores["both"][mode]["all"], bc.auc_draws(rows, z, weights),
                              rtol=0, atol=1e-13), "parent AUROC draws")
        for group in sr.NEGATIVES:
            effects.extend(estimate(arch, group, scores[group]["matched"], scores[group]["random"]))
    return records, effects


def verify_comparisons(effects, comparisons):
    for arch in bc.NETS:
        row, = (r for r in effects if (r["arch"], r["negatives"], r["scope"]) == (arch, "both", "all"))
        ref, = (r for r in comparisons if r["arch"] == arch and r["policy"] == "672"
                and r["contrast"] == "matched_minus_random" and r["metric"] == "auroc"
                and r["subset"] == "all")
        check(int(ref["n"]) == 576 and int(ref["draws"]) == fc.DRAWS and
              np.allclose([row[k] for k in ("random", "matched", "delta", "delta_lo", "delta_hi")],
                          [float(ref[k]) for k in ("before", "after", "delta", "lo", "hi")],
                          rtol=0, atol=1e-13), "frozen AUROC comparison")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("choice", "recheck", "out"):
        cli.add_argument("--"+k, type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    args = cli.parse_args()
    d = args.out
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and d.parent == ROOT/"scores"
          and d.name.startswith("dscale9r-") and d.resolve() == d and not d.exists(), "fresh CPU output")
    disk()
    prereg()
    start = stamp()
    data, sources, rows, weights = verify_parent(args.choice, args.recheck, args.sha256)
    d.mkdir()
    fc.save(d, "sources", sources)
    fc.save(d, "metrics", [dict(arch=a, mode=m, step=t, **fc.line(rows, v, "a6_recheck", "all"))
                           for (a, m, t), v in data.items()])
    for name in ("sources.csv", "metrics.csv"):
        check(digest(d/name) == digest(args.recheck/name), "DScale9 replay "+name)
    distribution = composition({r["category"] for r in rows})
    records, effects = analyze(data, rows, weights)
    with (args.recheck/"comparisons.csv").open() as f:
        verify_comparisons(effects, list(csv.DictReader(f)))
    fc.save(d, "balance_ranking", records)
    fc.save(d, "balance_ranking_effects", effects)
    fc.save(d, "balance_ranking_mix", distribution)
    new(d/"summary.json", dict(
        command=sys.orig_argv, kind="score-only", run=d.name, start=start, end=stamp(),
        host=socket.gethostname(), cpus=sorted(os.sched_getaffinity(0)), gpu_hours=0,
        python=sys.version, numpy=np.__version__, seed=fc.SEED, draws=fc.DRAWS,
        model=REVISION, dataset=REAL, panel=bc.fp.LOCK["a6_recheck"], plan=PLAN,
        choice=str(args.choice), choice_sha256=digest(args.choice),
        recheck=str(args.recheck), recheck_sha256=args.sha256,
        manifests=bc.PROBE.prereg(), prefix=bf.fit.LOCKS[bf.PREFIX],
        modules={**bc.modules(), "balance_ranking":digest(__file__), "scale_ranking":ALGORITHM,
                 "test_balance_ranking":digest(EXP/"tests/test_balance_ranking.py")},
        outputs={f.name:digest(f) for f in d.iterdir()}))
    print(d, digest(d/"summary.json"))


if __name__ == "__main__":
    main()

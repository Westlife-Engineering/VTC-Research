"""DScale3r 事后诊断。只在原复查工件上分解可见性排序。"""
import argparse
from collections import Counter
import os
from pathlib import Path
import socket
import sys

import numpy as np

from . import fit_choice as fc, scale_choice as sc, scale_prior as prior
from .locks import ROOT, REAL, REVISION, digest, disk
from .records import EXP, new, stamp
from .score_io import check

CHOICE = ROOT / "scores/dscale3-select-20261228T083421Z-gpu41-d9a4e6ae-99ad-4583-be10-d8eb74d4111c/scale_choices.json"
RECHECK = ROOT / "scores/dscale3-recheck-20261228T091032Z-gpu41-465fa3ee-94bc-4657-b9e9-f9096671827c"
SHA = "4e520a6c587c30550dabdf8b20671ca4c5ec390a3d02f1ac08c03faf6ff0d046"
STEPS = (576, 672)
MODES = ("new", "camera", "replay")
NEGATIVES = ("normal", "invisible", "both")


def panel(rows):
    for field in ("group_id", "object_id", "view_id"):
        check(len(set(r[field] for r in rows)) == len(rows), "duplicate "+field)
    states = np.asarray([r["visibility"] for r in rows])
    names, products = np.unique([r["category"] for r in rows], return_inverse=True)
    check(len(rows) == 576 and len(names) == 24 and
          Counter(states) == dict(visible=288, normal=144, invisible=144), "recheck cohort")
    positive = states == "visible"
    check(np.all(np.bincount(products[positive]) == 12) and
          np.all(np.bincount(products[~positive]) == 12), "per-product coverage")
    return states, products


def pair_counts(products, positive, negative, scores):
    """矩阵的行是可见工件所属产品，列是负例所属产品。"""
    z = np.asarray(scores, dtype=float)
    check(z.shape == products.shape == positive.shape == negative.shape
          and np.isfinite(z).all() and not (positive & negative).any()
          and positive.any() and negative.any(), "invalid paired input")
    n = int(products.max()) + 1
    bins = n*products[positive, None] + products[None, negative]
    left, right = z[positive, None], z[None, negative]

    def counts(mask):
        return np.bincount(bins[mask], minlength=n*n).reshape(n, n)

    pairs = np.bincount(bins.ravel(), minlength=n*n).reshape(n, n)
    wins, ties = counts(left > right), counts(left == right)
    return pairs, wins, ties


def resampled(pairs, wins, ties, reps):
    """第一行为观测值。完整重抽的对角块权重与产品内整簇重抽不同。"""
    credit = wins + .5*ties
    same, hit = pairs.diagonal(), credit.diagonal()
    mask = same > 0

    def ratio(num, den):
        check(np.all(den > 0), "empty product draw")
        return num / den

    def pooled(matrix):
        return ((reps @ matrix)*reps).sum(axis=1)

    total, points = pooled(pairs), pooled(credit)
    diagonal, scored = (reps**2 @ v for v in (same, hit))
    within = ratio(reps @ hit, reps @ same)
    across = ratio(points-scored, total-diagonal)
    full = ratio(points, total)
    squared = ratio(scored, diagonal)
    check(np.allclose((squared*diagonal + across*(total-diagonal))/total, full,
                      rtol=0, atol=1e-14), "resample reconstruction")
    return dict(within=within, across=across, all=full, within_squared=squared,
                within_macro=ratio(reps[:, mask] @ (hit[mask]/same[mask]), reps[:, mask].sum(1)),
                across_minus_within=across-within)


def observations(arch, mode, step, group, pairs, wins, ties):
    same = np.eye(len(pairs), dtype=bool)
    for scope, mask in (("within", same), ("across", ~same), ("all", np.ones_like(same))):
        n, w, t = (int(x[mask].sum()) for x in (pairs, wins, ties))
        yield dict(arch=arch, mode=mode, step=step, negatives=group, scope=scope,
                   product_pairs=int(np.count_nonzero(pairs[mask])), pairs=n,
                   wins=w, ties=t, losses=n-w-t, auroc=(w+.5*t)/n)


def comparisons(arch, group, scores):
    """每个时间点、差值和差中差均沿用相同抽样序号。"""
    for scope in scores["new", 576]:
        arms = {m:tuple(scores[m, t][scope] for t in STEPS) for m in MODES}
        effects = dict(arms)
        for a, b in sc.PAIRS:
            effects[a+"_minus_"+b] = tuple(x-y for x, y in zip(arms[a], arms[b], strict=True))
        for name, (early, late) in effects.items():
            row = dict(arch=arch, negatives=group, scope=scope, contrast=name)
            for key, vec in (("step576", early), ("step672", late), ("change", late-early)):
                row[key] = float(vec[0])
                row[key+"_lo"], row[key+"_hi"] = fc.ci(vec[1:])
            yield row


def analyze(data, rows, draws=fc.DRAWS):
    states, products = panel(rows)
    positive = states == "visible"
    # 按产品字典序生成计数，沿用 DScale3 的抽样序列。
    reps = np.vstack((np.ones(24), np.rint(24*fc.product_matrix(np.arange(24), draws))))
    check(np.all(reps.sum(axis=1) == 24), "draw size")
    records, effects = [], []
    for arch in sc.NETS:
        results = {g:{} for g in NEGATIVES}
        for mode in MODES:
            for step in STEPS:
                z = np.asarray(data[arch, mode, step]["vis_score"], float)
                blocks = {}
                for group in NEGATIVES:
                    negative = ~positive if group == "both" else states == group
                    blocks[group] = pair_counts(products, positive, negative, z)
                    scores = resampled(*blocks[group], reps)
                    results[group][mode, step] = scores
                    obs = list(observations(arch, mode, step, group, *blocks[group]))
                    keep = positive | negative
                    reference = fc.auroc(positive[keep], z[keep])
                    check(abs(reference-scores["all"][0]) < 1e-14 and
                          all(r["auroc"] == scores[r["scope"]][0] for r in obs),
                          "AUROC mismatch")
                    records.extend(obs)
                for i in range(3):
                    check(np.array_equal(blocks["normal"][i] + blocks["invisible"][i],
                                         blocks["both"][i]), "negative partition mismatch")
        for group in NEGATIVES:
            effects.extend(comparisons(arch, group, results[group]))
    return records, effects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    d = parser.parse_args().out
    check(__debug__ and d.parent == ROOT/"scores" and d.resolve() == d
          and d.name.startswith("dscale3r-") and not d.exists(), "new output")
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    disk()
    start = stamp()
    data, sources, rows = prior.verified(CHOICE, RECHECK, SHA)
    d.mkdir()
    fc.save(d, "sources", sources)
    fc.save(d, "metrics", [dict(arch=a, mode=m, step=t, **fc.line(rows, v, "a6_recheck", "all"))
                           for (a, m, t), v in data.items()])
    for name in ("sources.csv", "metrics.csv"):
        check(digest(d/name) == digest(RECHECK/name), "DScale3 replay "+name)
    records, effects = analyze(data, rows)
    fc.save(d, "scale_ranking", records)
    fc.save(d, "scale_ranking_effects", effects)
    margins = [dict(group_id=r["group_id"], category=r["category"], visibility=r["visibility"],
                    **{f"{a}_{m}_{t}":data[a, m, t]["vis_score"][i]
                       for a in sc.NETS for m in MODES for t in STEPS}) for i, r in enumerate(rows)]
    fc.save(d, "margins", margins)
    new(d/"summary.json", dict(
        command=sys.orig_argv, kind="score-only", start=start, end=stamp(), run=d.name,
        host=socket.gethostname(), cpus=sorted(os.sched_getaffinity(0)), gpu_hours=0,
        python=sys.version, numpy=np.__version__, seed=fc.SEED, draws=fc.DRAWS,
        model=REVISION, dataset=REAL, panel=sc.fp.LOCK["a6_recheck"],
        choice=str(CHOICE), choice_sha256=digest(CHOICE), recheck=str(RECHECK), recheck_sha256=SHA,
        modules={**sc.modules(), "scale_prior":digest(prior.__file__), "scale_ranking":digest(__file__),
                 "test_scale_ranking":digest(EXP/"tests/test_scale_ranking.py")},
        outputs={f.name:digest(f) for f in d.iterdir()}))
    print(d, digest(d/"summary.json"))


if __name__ == "__main__":
    main()

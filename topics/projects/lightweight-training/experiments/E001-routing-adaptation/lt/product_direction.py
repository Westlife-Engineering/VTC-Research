"""DScale3s/9s. Decompose positive/negative pairs by direction on the frozen recheck."""
import argparse
import csv
import os
from pathlib import Path
import socket
import sys

import numpy as np

from . import scale_ranking as sr, balance_ranking as br, fit_choice as fc
from .locks import ROOT, REAL, REVISION, digest, disk
from .records import EXP, new, stamp
from .score_io import check

PLAN = "b2205373ded23d7cd2679eddd7a5b0415a12deccfa8ed0a1b57bb41130eb8776"
MIX = "d44544d7be11386261f15fc682e1fed2e53358677231b3052b98393aaa1e903d"
DIRECTIONS = ("HL", "LH", "HH", "LL")


def split(names):
    path = EXP/"results/scale_prior_mix.csv"
    check(digest(path) == MIX and digest(EXP/"records/PRODUCT-DIRECTION.md") == PLAN, "frozen split")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    x = {r["product"]:float(r["delta_last"]) for r in rows}
    check(set(names) == set(x) and len(rows) == len(x) == 24 and
          sum(v > 0 for v in x.values()) == 9 and sum(v < 0 for v in x.values()) == 15, "H/L coverage")
    for r in rows:
        direct = (int(r["new_last_positive"])/int(r["new_last_n"])
                  - int(r["camera_last_positive"])/int(r["camera_last_n"]))
        check(abs(direct-x[r["product"]]) < 1e-12, "training fractions")
    return np.array([x[p] > 0 for p in names])


def weights(high, draws=fc.DRAWS, seed=fc.SEED):
    check(high.dtype == np.bool_ and high.ndim == 1 and high.any() and (~high).any(), "group support")
    rng = np.random.default_rng(seed)
    out = np.ones((draws+1, len(high)), dtype=float)
    for keep in high, ~high:
        n = int(keep.sum())
        out[1:, keep] = rng.multinomial(n, np.full(n, 1/n), size=draws)
    return {"H":out*high, "L":out*~high}


def directions(products, positive, negative, scores, reps):
    pairs, wins, ties = sr.pair_counts(products, positive, negative, scores)
    values, details = {}, []
    nsum = wsum = tsum = 0
    for key in DIRECTIONS:
        left, right = reps[key[0]], reps[key[1]]
        def block(z):
            return ((left @ z)*right).sum(1)
        n, w, t = (block(z) for z in (pairs, wins, ties))
        score = np.divide(w+.5*t, n, out=np.full_like(n, np.nan, dtype=float), where=n > 0)
        values[key] = score
        pos = positive & (left[0, products] > 0)
        neg = negative & (right[0, products] > 0)
        check(pos.sum()*neg.sum() == n[0], "pair count")
        if n[0]:
            ref = fc.auroc(pos[pos | neg], scores[pos | neg])
            check(abs(score[0]-ref) < 1e-12, "directional AUROC")
        details.append(dict(direction=key, positives=int(pos.sum()), negatives_n=int(neg.sum()),
                            pairs=int(n[0]), wins=int(w[0]), ties=int(t[0]),
                            losses=int(n[0]-w[0]-t[0]), auroc=float(score[0]) if n[0] else None))
        nsum, wsum, tsum = nsum+n, wsum+w, tsum+t
    full = reps["H"]+reps["L"]
    for m, v in ((pairs, nsum), (wins, wsum), (ties, tsum)):
        check(np.array_equal(((full @ m)*full).sum(1), v), "direction partition")
    keep = positive | negative
    check(abs((wsum[0]+.5*tsum[0])/nsum[0]-fc.auroc(positive[keep], scores[keep])) < 1e-12,
          "full AUROC")
    values["signed"] = values["HL"] - values["LH"]
    values["absolute"] = np.abs(values["signed"])
    return values, details


def interval(values):
    valid = values[1:][np.isfinite(values[1:])]
    estimate = float(values[0]) if np.isfinite(values[0]) else None
    lo, hi = np.quantile(valid, [.025, .975]) if len(valid) else (None, None)
    return dict(value=estimate, lo=lo, hi=hi, draws=len(valid))


def analysis(data, rows, balance=False):
    states, products = sr.panel(rows)
    names = sorted({r["category"] for r in rows})
    high = split(names)
    reps = weights(high)
    arms = ("matched", "random") if balance else sr.MODES
    steps = (672,) if balance else sr.STEPS
    pairs = (arms,) if balance else sr.sc.PAIRS
    records, effects = [], []
    for arch in sr.sc.NETS:
        for group in sr.NEGATIVES:
            positive = states == "visible"
            negative = ~positive if group == "both" else states == group
            base = dict(arch=arch, negatives=group)
            grid = {}
            for arm in arms:
                for step in steps:
                    score = np.asarray(data[arch, arm, step]["vis_score"], dtype=float)
                    grid[arm, step], counts = directions(products, positive, negative, score, reps)
                    records.extend(dict(**base, arm=arm, step=step, **r) for r in counts)
            for scope in (*DIRECTIONS, "signed", "absolute"):
                vec = {m:{str(t):grid[m, t][scope] for t in steps} for m in arms}
                for left, right in pairs:
                    vec[left+"_minus_"+right] = {t:v-vec[right][t] for t, v in vec[left].items()}
                for label, values in vec.items():
                    if not balance:
                        values["change"] = values["672"]-values["576"]
                    effects.extend(dict(**base, direction=scope, contrast=label,
                                        step=t, **interval(v)) for t, v in values.items())
    return records, effects, dict(zip(names, high))


def training(groups):
    proof = br.composition(set(groups))
    out = []
    for start, end in sorted({(r["start"], r["end"]) for r in proof}):
        for mode in ("matched", "random"):
            for h in (True, False):
                part = [r for r in proof if r["start"] == start and r["end"] == end and
                        r["mode"] == mode and groups[r["product"]] == h]
                check(len(part) == (9 if h else 15), "training groups")
                n, p, old = (sum(r[key] for r in part) for key in ("all_n", "all_visible", "old_n"))
                check(n and (mode != "matched" or 2*p == n), "training mass")
                out.append(dict(start=start, end=end, mode=mode, group="H" if h else "L",
                                n=n, visible=p, old=old, rate=p/n, old_share=old/n))
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--choice", type=Path)
    cli.add_argument("--recheck", type=Path)
    cli.add_argument("--sha256")
    a = cli.parse_args()
    args = (a.choice, a.recheck, a.sha256)
    balance = all(args)
    check(balance or not any(args), "all DScale9 arguments are required together")
    d = a.out
    tag = "dscale9s-" if balance else "dscale3s-"
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and d.parent == ROOT/"scores"
          and d.name.startswith(tag) and d.resolve() == d and not d.exists(), "fresh CPU output")
    start = stamp()
    disk()
    br.prereg()
    choice, parent, sha = args if balance else (sr.CHOICE, sr.RECHECK, sr.SHA)
    if balance:
        data, sources, rows, _ = br.verify_parent(choice, parent, sha)
    else:
        data, sources, rows = sr.prior.verified(choice, parent, sha)
    records, effects, groups = analysis(data, rows, balance)
    d.mkdir()
    fc.save(d, "sources", sources)
    fc.save(d, "metrics", [dict(arch=k[0], mode=k[1], step=k[2],
                                **fc.line(rows, v, "a6_recheck", "all")) for k, v in data.items()])
    for name in ("sources.csv", "metrics.csv"):
        check(digest(d/name) == digest(parent/name), "parent replay "+name)
    if balance:
        fc.save(d, "training", training(groups))
    fc.save(d, "direction", records)
    fc.save(d, "effects", effects)
    new(d/"summary.json", dict(
        command=sys.orig_argv, kind="score-only", run=d.name, start=start, end=stamp(),
        host=socket.gethostname(), cpus=sorted(os.sched_getaffinity(0)), gpu_hours=0,
        python=sys.version, numpy=np.__version__, seed=fc.SEED, draws=fc.DRAWS, groups={
            "H":[k for k,v in groups.items() if v], "L":[k for k,v in groups.items() if not v]},
        model=REVISION, dataset=REAL, plan=PLAN, mix=MIX, choice=str(choice), choice_sha256=digest(choice),
        recheck=str(parent), recheck_sha256=sha,
        modules={Path(p).name:digest(p) for p in (__file__, br.__file__, sr.__file__, sr.prior.__file__,
                                                  EXP/"tests/test_product_direction.py")},
        outputs={f.name:digest(f) for f in d.iterdir()}))
    print(d, digest(d/"summary.json"))


if __name__ == "__main__":
    main()

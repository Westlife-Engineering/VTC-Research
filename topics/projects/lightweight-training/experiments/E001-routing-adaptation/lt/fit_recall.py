"""A6e. Descriptive normal-FPR slices of the accepted A6 recheck. No fitting."""
import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np

from . import fit_choice as f
from .fit_probe import LOCK
from .locks import ROOT, digest
from .records import new, read
from .score_io import check

TARGETS = (10, 5, 20)  # percent
PANEL = "a6_recheck"


def product_counts(products, draws=f.DRAWS):
    """Integer multiplicities, including an unresampled first row. A6 blocks are equal."""
    _, sizes = np.unique(products, return_counts=True)
    check(len(sizes) > 1 and sizes.min() == sizes.max(), "unequal product sizes")
    weights = f.product_matrix(products, draws) * len(products)
    check(np.allclose(weights, weights.round()), "fractional product copies")
    return np.vstack((np.ones(len(products), dtype=int), weights.round().astype(int)))


def ratio(num, den):
    return np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0)


def auc(score, pos, neg, w):
    """Count concordant pairs per draw, counting tied pairs by half."""
    order = score.argsort()
    starts = np.r_[0, np.flatnonzero(np.diff(score[order]))+1]
    def blocks(mask):
        return np.add.reduceat(w[:, order]*mask[order], starts, axis=1)
    p, n = blocks(pos), blocks(neg)
    return ratio((p*(2*n.cumsum(axis=1)-n)).sum(axis=1), 2*p.sum(axis=1)*n.sum(axis=1))


def operating_points(score, normal, alarm, w):
    """Boundary is the first normal score whose whole tie block exceeds the budget."""
    yield "raw", None, None, None, alarm[None, :]
    yield "margin0", None, 0., 0., (score > 0)[None, :]
    order = np.flatnonzero(normal)[np.argsort(-score[normal])]
    cumulative = w[:, order].cumsum(axis=1)
    total = cumulative[:, -1]
    for pct in TARGETS:
        budget = pct * total
        index = (100*cumulative <= budget[:, None]).sum(axis=1)
        # An all-zero normal block has no ROC slice. Exclude that draw from all slice rates.
        cut = score[order[np.minimum(index, len(order)-1)]]
        above = score > cut[:, None]
        tied = score == cut[:, None]
        n_above = (w * (normal & above)).sum(axis=1)
        n_tied = (w * (normal & tied)).sum(axis=1)
        mix = ratio(budget-100*n_above, 100*n_tied)
        valid = total > 0
        check(np.all((mix[valid] >= 0) & (mix[valid] < 1)), "boundary mass")
        discrete = np.where(valid[:, None], above, np.nan)
        yield "discrete", pct, cut[0], 0., discrete
        yield "interpolated", pct, cut[0], mix[0], discrete + mix[:, None]*tied


def interval(values):
    draws = values[1:]
    valid = draws[np.isfinite(draws)]
    check(np.isfinite(values[0]) and len(valid), "undefined estimate")
    return (*f.ci(valid), len(valid))


def estimate(y, data, w):
    visible, normal, invisible = (y == state for state in ("visible", "normal", "invisible"))
    check(np.all(visible | normal | invisible) and all(m.any() for m in (visible, normal, invisible))
          and w.shape[1] == len(y) and np.all(w[0] == 1), "panel coverage")
    score = data["vis_score"]
    check(score.shape == y.shape and np.isfinite(score).all(), "invalid margin")
    for field in ("vis_alarm", "joint_strict", "singles", "vis_invalid"):
        x = data[field]
        check(x.shape == y.shape and np.isin(x, (0, 1)).all(), "invalid "+field)
    strict = data["joint_strict"].astype(bool)
    check(not strict[~visible].any(), "strict attribute outside visible")
    info = dict(visible=visible.sum(), normal=normal.sum(), invisible=invisible.sum(),
                raw_singles=int(data["singles"][visible].sum()), strict_both=strict.sum(),
                invalid_vis=int(data["vis_invalid"].sum()), zero_margin=(score == 0).sum())
    masks = dict(recall=visible, normal_fpr=normal, invisible_fpr=invisible, triplet=visible)
    rank = dict(auroc=auc(score, visible, ~visible, w), normal_auroc=auc(score, visible, normal, w))
    check(np.isclose(rank["auroc"][0], f.auroc(visible, score)), "AUROC mismatch")
    points, stats = [], {}
    for mode, pct, cut, mix, alarm in operating_points(score, normal, data["vis_alarm"], w):
        row = dict(info, mode=mode, target_pct=pct, boundary=cut, tie_fraction=mix,
                   normal_tied=(normal & (score == cut)).sum() if cut is not None else None)
        for name, mask in masks.items():
            hits = alarm * strict if name == "triplet" else alarm
            outcomes = hits[0, mask]
            block = w[:, mask]
            rates = ratio((block*hits[:, mask]).sum(axis=1), block.sum(axis=1))
            if name == "normal_fpr" and pct is not None:
                valid = rates[np.isfinite(rates)]
                check(np.all(valid <= pct/100+1e-12) and
                      (mode == "discrete" or np.allclose(valid, pct/100)), "FPR budget")
                if mode == "interpolated":
                    rates[np.isfinite(rates)] = pct/100  # exact by construction, avoid spurious contrasts
            row[name+"_count"] = outcomes.sum()
            row[name] = rates[0]
            row[name+"_lo"], row[name+"_hi"], row[name+"_draws"] = interval(rates)
            stats[mode, pct, name] = (rates, outcomes if mode != "interpolated" else None)
        for name, rates in rank.items():
            row[name] = rates[0]
            row[name+"_lo"], row[name+"_hi"], row[name+"_draws"] = interval(rates)
            stats["rank", None, name] = (rates, None)
        points.append(row)
    return points, stats


def comparisons(chosen):
    for (arch, phase), step in chosen.items():
        target = f.key(arch, phase, step)
        base = f.key("m512", phase, chosen["m512", phase])
        for s in f.START:
            fixed = f.key(arch, phase, s)
            yield phase, "selected_vs_"+str(s), fixed, target, None
            if arch != "m512" and s:
                ref = f.key("m512", phase, s)
                yield phase, "equal_steps", ref, fixed, None
                yield phase, "selection_interaction", base, target, s
        if arch != "m512":
            yield phase, "selected_vs_selected", base, target, None


def contrasts(stats, chosen):
    for phase, name, before, after, common in comparisons(chosen):
        for k, (left, a) in stats[before].items():
            right, b = stats[after][k]
            up = down = None
            if common is not None:
                left = left - stats[f.key(before[0], phase, common)][k][0]
                right = right - stats[f.key(after[0], phase, common)][k][0]
            elif a is not None:
                up, down = (b > a).sum(), (b < a).sum()
                check(np.isclose(right[0]-left[0], (up-down)/len(a)), "transition accounting")
            delta = right-left
            lo, hi, draws = interval(delta)
            yield dict(arch=after[0], phase=phase, comparison=name, before_arch=before[0],
                       before_step=before[2], after_step=after[2], common_reference=common,
                       mode=k[0], target_pct=k[1], metric=k[2], before=left[0], after=right[0],
                       delta=delta[0], lo=lo, hi=hi, draws=draws, up=up, down=down)


def frozen(choice, recheck):
    """Read only the accepted fit_choice evidence list, never enumerate other runs."""
    for path, name in ((choice, "choices.json"), (recheck, "summary.json")):
        check(path.parent.parent == ROOT/"scores" and path.name == name
              and path.resolve() == path, "canonical score paths")
    selection, receipt = read(choice.parent/"summary.json"), read(recheck)
    check(selection["stage"] == "select" and receipt["stage"] == "recheck"
          and selection["version"] == receipt["version"] == f.VERSION
          and selection["outputs"]["choices.json"] == digest(choice) == receipt["choice"],
          "unmatched or incomplete A6 selection and recheck")
    for filename in ("recheck.csv", "effects.csv", "sources.csv"):
        check(digest(recheck.parent/filename) == receipt["outputs"][filename], "changed "+filename)
    c = read(choice)
    chosen = {(d["arch"], d["phase"]): d["minimum"] for d in c["decisions"]}
    check(c["version"] == f.VERSION and c["select"] == LOCK["a6_select"] and c["recheck"] == LOCK[PANEL]
          and len(chosen) == len(c["decisions"])
          and set(chosen) == {(a,p) for a in f.ARCHES for p in f.PHASES}
          and set(chosen.values()) <= set(f.GRID), "choice coverage")
    keys = sorted({f.key(a,p,s) for (a,p), t in chosen.items() for s in (*f.START, t)})
    with (recheck.parent/"sources.csv").open() as stream:
        sources = list(csv.DictReader(stream))
    check([tuple(row) for row in c["needed"]] == keys and len(sources) == len(keys)
          and len({r["run"] for r in sources}) == len(keys)
          and len(c["evaluations"]) == len(keys), "checkpoint coverage")
    for k, src in zip(keys, sources, strict=True):
        label = f.plan("recheck", *k)["label"]
        check(src["label"] == label and src["stage"] == "recheck"
              and src["checkpoint_sha256"] == c["evaluations"][label]
              and src["run"] and Path(src["run"]).name == src["run"] and src["run"] != "..",
              "unexpected recheck source")
    return chosen, keys, sources


def main():
    ap = argparse.ArgumentParser()
    for flag in ("--out", "--choice", "--recheck"):
        ap.add_argument(flag, type=Path, required=True)
    args = ap.parse_args()
    start = time.monotonic()
    d = args.out
    check(d.parent == ROOT/"scores" and not d.exists(), "fresh scores location")
    chosen, keys, sources = frozen(args.choice, args.recheck)
    d.mkdir()
    rows, sha = f.manifest(PANEL)
    check(sha == LOCK[PANEL], "panel lock")
    w = product_counts([r["category"] for r in rows])
    y = np.array([r["visibility"] for r in rows])
    locks, stats, points = {}, {}, []
    for k, src in zip(keys, sources, strict=True):
        data, meta = f.parse(ROOT/"runs"/src["run"], "recheck", *k, locks, args.choice)
        check({field:str(value) for field,value in meta.items()} == src, "recheck provenance")
        estimates, stats[k] = estimate(y, data[PANEL], w)
        points.extend(dict(arch=k[0], phase=k[1], step=k[2], **row) for row in estimates)
        print(src["label"], src["run"], "verified", flush=True)
    f.save(d, "sources", sources)
    f.save(d, "points", points)
    f.save(d, "effects", list(contrasts(stats, chosen)))
    new(d/"summary.json", dict(stage="A6e", version=f.VERSION, command=sys.argv, python=sys.version,
        numpy=np.__version__, choice=digest(args.choice), recheck=digest(args.recheck), panel=sha,
        seed=f.SEED, draws=f.DRAWS, targets_pct=TARGETS, elapsed=time.monotonic()-start,
        modules={m:digest(Path(__file__).with_name(m+".py"))
                 for m in ("fit_probe", "fit_read", "fit_choice", "fit_recall")},
        outputs={p.name:digest(p) for p in sorted(d.glob("*.csv"))}))
    print(d, digest(d/"summary.json"))


if __name__ == "__main__":
    main()

"""DINO13. Restriction after encoding, keeping fit controls and actual calls separate."""

from collections import defaultdict
import csv
import numpy as np
from common import OUT, save, expired, parent_file, sha
from contrast.score import P
from evidence.policy import standard
from evidence.verify import mask_cells
from phasegrid.score import split
from peakspace.pair import load as prior_routes
from peakspace.peaks import select, get
from peakspace.read import analysis, compare
from scale.score import alerts
from scorecard import read, parents, table
from smalltower.pairs import formula, online, cutoff_law, summarize
from smalltower.score import load as prior, TAPS
from spatialzoom.regions import BUDGETS, POLICIES, READS, proposals, keep, keys

RATE = "m14 roc05 auc_all joint forced_rank fixed_rank delta".split()


def data(curve, read9, p):
    rows, h, g, tiny, bank = prior_routes(read9, p)
    heat = []
    for side in (280, 784):
        job = read(curve)["index"][p][str(side)]
        maps = prior(job, "half", side)[:, TAPS.index(12), 2]
        grid = split(maps, side)
        for arm in READS if side == 784 else ("g2",):
            np.testing.assert_array_equal(select(grid, side // 14, arm).score, bank[side, arm]["score"])
        heat.append(grid)
    return rows, h, g, tiny, bank, heat


def first(a, tiny, mask):
    # Initial location from the low resolution only, never used for ranking an area by GT.
    return a["hit"]


def route(x, y, hit, head, rows, g, tiny, fixed=None):
    z = formula(x, y, "r15")
    t = z[:16].max() if fixed is None else fixed
    alert, call = online(x, y, t, "r15")
    assert np.array_equal(z > t, alert)
    last = np.where(call[tiny], hit, head)
    return dict(z=z, t=t, alert=alert, call=call, last=last)


def outcomes(rows, g, tiny, a, base, original, kept, truth, mask, est):
    x = a["z"]
    label = get(mask, est.positions[tiny]).any(1)
    cover = (mask & kept[tiny]).any(1)
    assert np.all(label <= cover)
    ref_hit = get(mask, truth.positions[tiny]).any(1)
    head = a["hit"]
    orig = route(x, base["z"], ref_hit, head, rows, g, tiny)
    scaled = (est.score - base["score"][:16].mean()) / base["score"][:16].std()
    stable = route(x, scaled, label, head, rows, g, tiny, orig["t"])
    np.testing.assert_array_equal(stable["call"], orig["call"])
    own = route(x, standard(est.score), label, head, rows, g, tiny)
    dev = np.arange(16, len(rows))
    neg = g["neg"]
    forced = summarize(est.score, g, rows)[0]
    stats, _, beats, m = summarize(own["z"], g, rows)
    ctrl, _, refbeats, m0 = summarize(orig["z"], g, rows)
    cut, pmf = cutoff_law(own["z"][neg])
    verdict, active = online(x[tiny], standard(est.score)[tiny], cut[:, None], "r15")
    np.testing.assert_allclose(pmf @ verdict, m, atol=1.0e-11)
    joint = float((pmf @ (verdict & np.where(active, label, head))).mean())
    fixed_rank = alerts(stable["z"][tiny, None] > stable["z"][neg], 14).mean()
    orig_call = orig["call"]
    called = orig_call[tiny]
    within = get(kept, truth.positions)
    same = np.all(est.positions == truth.positions, 1)
    exact = est.score == truth.score
    common = alerts(refbeats & beats, 14)
    interventions = orig["alert"] & ~(x > orig["t"])
    assert np.all(~interventions | orig_call)
    info = dict(
        m14=m.mean(),
        roc05=stats["roc05"],
        auc_all=stats["auc_all"],
        joint=joint,
        forced_rank=forced["m14"],
        fixed_rank=fixed_rank,
        delta=m.mean() - m0.mean(),
        rank_up=(m - common).sum(),
        rank_down=(m0 - common).sum(),
        micro=stats["micro"],
        fp=stats["fp"],
        tp=stats["tp"],
        win=stats["win"],
        calls=own["call"][dev].sum(),
        new_calls=(own["call"] & ~orig_call)[dev].sum(),
        fewer_calls=(orig_call & ~own["call"])[dev].sum(),
        last_hit=own["last"].sum(),
        last_both=(own["last"] & own["alert"][tiny]).sum(),
        forced_coverage=cover.sum(),
        forced_hit=label.sum(),
        first_peak=within[dev, 0].sum(),
        both_peaks=within[dev].all(1).sum(),
        exact=exact[dev].sum(),
        original=orig_call[dev].sum(),
        open_peak=(within[dev, 0] & orig_call[dev]).sum(),
        open_exact=(exact[dev] & orig_call[dev]).sum(),
        open_same=(same[dev] & orig_call[dev]).sum(),
        open_tiny=called.sum(),
        open_cover=(cover & called).sum(),
        open_top=(within[tiny, 0] & called).sum(),
        open_both=(within[tiny].all(1) & called).sum(),
        open_hit=(label & called).sum(),
        open_keep=(label & called & ref_hit).sum(),
        open_found=(label & called & ~ref_hit).sum(),
        open_hit_original=(called & ref_hit).sum(),
        rescue=interventions[tiny].sum(),
        rescue_kept=(stable["alert"] & interventions)[tiny].sum(),
    )
    for tag, item in (("fixed", stable), ("own", own)):
        report = item["alert"]
        added = report & ~orig["alert"]
        removed = ~report & orig["alert"]
        info.update(
            {
                tag + "_" + k: v
                for k, v in dict(
                    micro_add=added[tiny].sum(),
                    micro_drop=removed[tiny].sum(),
                    fp_add=added[neg].sum(),
                    fp_drop=removed[neg].sum(),
                    hit=item["last"].sum(),
                    localized=(item["last"] & report[tiny]).sum(),
                ).items()
            }
        )
    return info, own, stable


def summarize_all(records):
    grouped = defaultdict(list)
    for r in records:
        grouped[r["arm"]].append(r)
    rows = []
    for k, parts in grouped.items():
        assert len(parts) == 6
        out = {}
        for name in parts[0]:
            if name in ("arm", "readout", "policy", "budget"):
                out[name] = parts[0][name]
            elif name != "product":
                vals = np.array([r[name] for r in parts])
                out[name] = vals.mean() if name in RATE else vals.sum()
                if name == "delta":
                    loo = (vals.sum() - vals) / 5
                    out.update(loo_min=loo.min(), loo_max=loo.max(), positive=int((vals > 1.0e-10).sum()))
        rows.append(out)
    return rows


def main():
    curve, read9, pair9 = parents()[:3]
    assert read(pair9)["read"] == read9 and read(read9)["curve"] == curve
    report = []
    logs = []
    baseline = {r["arm"]: r for r in csv.DictReader(parent_file(pair9, "macro.csv").open())}
    for p in P:
        expired()
        rows, h, g, tiny, bank, (low, high) = data(curve, read9, p)
        mask = mask_cells([rows[i] for i in tiny], 56) > 0
        priority = proposals(low, rows + h)
        storage = {"order." + k: v.astype(np.int16) for k, v in priority.items()}
        best = {r: select(high, 56, r) for r in READS}
        for key, (policy, budget) in keys().items():
            kept = keep(priority[policy], budget) if policy != "full" else np.ones_like(high, bool)
            sparse = np.where(kept, high, -np.inf)
            for arm in READS:
                x = select(sparse, 56, arm)
                metrics, own, fixed = outcomes(
                    rows, g, tiny, bank[280, "g2"], bank[784, arm], high, kept, best[arm], mask, x
                )
                assert not metrics["fixed_micro_add"] and not metrics["fixed_fp_add"]
                label = arm + "." + key
                report.append(
                    dict(product=p, arm=label, readout=arm, policy=policy, budget=budget, **metrics)
                )
                storage[label + ".score"] = x.score
                storage[label + ".coords"] = x.positions.astype(np.int16)
                storage[label + ".alert"] = own["alert"]
                storage[label + ".fixed"] = fixed["alert"]
        save(p + ".json", dict(ids=[r["id"] for r in rows + h]))
        np.savez_compressed(OUT / (p + ".npz"), **storage)
        logs.extend(dict(product=p, label=k, hash=sha(v.tobytes())) for k, v in storage.items())
    totals = summarize_all(report)
    for row in totals:
        if row["policy"] == "full":
            orig = baseline["g2_" + row["readout"]]
            for k, f in (
                ("m14", "m14"),
                ("joint", "m14_hit"),
                ("last_hit", "hit"),
                ("last_both", "alert_hit"),
                ("micro", "micro"),
                ("fp", "fp"),
                ("calls", "calls"),
            ):
                assert abs(row[k] - float(orig[f])) < 1.0e-10
    table("checks.csv", logs)
    table("macro.csv", totals)
    table("product.csv", report)
    save(
        "summary.json",
        dict(
            curve=curve,
            read9=read9,
            pair9=pair9,
            products=P,
            budgets=BUDGETS,
            policies=POLICIES,
            n=506,
            readouts=READS,
            full="Unchanged full context. Restrict only post-encoder candidates.",
            fixed="Freeze calibration of full route, so the exact same pieces receive second reads.",
            own="Refit second scale and cutoff per policy. Rank and true stop location reported separately.",
        ),
    )


if __name__ == "__main__":
    main()

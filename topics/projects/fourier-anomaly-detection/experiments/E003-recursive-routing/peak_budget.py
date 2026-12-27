"""D118. Replay verified 72/192 calls conditional on retention of the R69 peaks."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import sys

import numpy as np

import budget_shuffle as bs
import paired
from designs import P, M


ALIGNED, SHIFT = NEW = ("b118_aligned", "b118_shift")
LONG, SHORT = "r69_mad", "b109_short"
DYNAMIC = {"b109_H_short": "H", "b109_L_short": "L"}
POLICIES = (LONG, SHORT, *DYNAMIC, *NEW)
CONTROLS = (LONG, SHORT, *DYNAMIC, P, M)
TABLES = ("cost", "strata", "shuffle")


def config(name="D118", *, parent="R109", score="S109"):
    pred = ["R01", "R69", parent]
    return dict(name=name, kind="analysis", program="peak_budget.py", decision="records/D118.md",
                parents=["Q22", "D109i", *pred, score], pred=pred, score=score,
                samples=["support", "A", "calibration", "latency_A"],
                code=["test_peak_budget.py", "paired.py", "STATS.md", "budget_shuffle.py",
                      "budget_source.py", "budget_score.py", "budget_anchors.py", "budget_verify.py",
                      "mosaic_verify.py", "row_verify.py", "row_memory.py", "row_subset.py",
                      "map_store.py", "spatial_mean.py", "simple_medoid.py", "route_arms.py",
                      "designs.py", "tables.py", "reference_tables.py", "records/R109.md"],
                seed=42, reps=2000, draws=999, reserve_bytes=200_000_000,
                outputs=["summary.json", "details.json", "cases.jsonl", "choices.jsonl",
                         *(t+".json" for t in TABLES)])


def design():
    arms = [*NEW, *CONTROLS]
    d = dict(arms=arms, pairs=[[a, b] for a in NEW for b in CONTROLS]+[[ALIGNED, SHIFT]],
             budgets={a: 72 if a == SHORT else 192 if a in (LONG, P, M) else [72, 192] for a in arms})
    paired.design(d)
    return d


def peaks(x):
    """R69's accumulation order. Resolve a tie for inclusion by original cell index."""
    assert x.shape == (4, 576) and x.dtype == np.float32 and 0 <= x.min() and x.max() <= 2
    z = x[0].astype(np.float64)
    for layer in x[1:]:
        z += layer
    i, j = np.argsort(-z, kind="stable")[:2].tolist()
    return (i, j), float((z[i]+z[j])*8), bool(np.count_nonzero(z >= z[j]) > 2)


def retain(pair, prefix):
    """No scores, class labels, suffix positions, or calibration information."""
    assert len(pair) == len(set(pair)) == 2 and len(prefix) == len(set(prefix)) == 72
    assert all(type(i) is int and 0 <= i < 576 for i in (*pair, *prefix))
    kept = set(prefix)
    return {a: sum((i+offset) % 576 in kept for i in pair)
            for a, offset in zip(NEW, (0, 288), strict=True)}


def choose(arm, branch, counts):
    assert arm in POLICIES and branch in ("L", "H")
    return counts[arm] == 2 if arm in NEW else arm == SHORT or DYNAMIC.get(arm) == branch


def load(cfg, trace):
    import budget_score as score
    import budget_source as src
    import row_verify as rv
    from budget_verify import verify_record
    from control import digest
    from runio import rows
    from study import check_stop, path_for, select_paths
    from verify_run import readlines

    assert LONG == src.PARENT and SHORT == score.SHORT and DYNAMIC == score.DYNAMIC
    data = rows(["A", "calibration"])
    samples = {s["id"]: s for s in data}
    assert len(samples) == len(data) == 12221
    ranks = src.lookup(path_for("D109i", "out/choices.jsonl"), samples)
    pred = {a: {} for a in design()["arms"]}
    obs, cuts = {}, {}

    def records(tag, arms):
        for path in select_paths([tag]):
            check_stop()
            for r in readlines(path):
                if r["arm"] in arms:
                    sid = r["id"]
                    yield sid, samples[sid], ranks[sid], r

    r01, r69, r109 = cfg["pred"]
    with rv.RowEvidence("Q22") as q:
        for sid, s, g, r in records(r69, (LONG,)):
            b = g["branch"]
            assert sid not in obs and all(s[k] == g[k] for k in ("role", "sha256"))
            assert r["branch"] == b and r["action"] == src.ACTIONS[b]
            score.verify(s, r, LONG, 192, g[b])
            meta = q.index[sid]
            sig = {key: r[key] for key in src.COMMON if key not in ("sha256", "role")}
            assert meta["support_index"] is None and meta["signature"] == digest(sig)
            assert meta["visual"] == sig["visual_hash"] and meta["merger"] == r["merger_sha"]
            x = rv.four(q.read(s), "typical")
            assert rv.sha_array(x) == r["maps_sha"] and rv.sha_array(x[0]) == r["merger_sha"]
            pair, pool, tie = peaks(x)
            cut = r["signals"]["cut"]
            assert math.isfinite(cut) and cuts.setdefault(meta["key"], cut) == cut
            assert pool == r["signals"]["pool"] and b == ("H" if pool >= cut else "L")
            counts = retain(pair, g[b][:72])
            rec = {k: s[k] for k in ("id", "dataset", "product", "group_id", "role", "label", "tiny")}
            obs[sid] = dict(rec, branch=b, counts=counts, tie=tie, sig=sig, long=r["score"])
            pred[LONG][sid] = score.value(s, r)
            trace.write(json.dumps(dict(id=sid, branch=b, peaks=pair, tie=tie, counts=counts,
                                        maps_sha=r["maps_sha"], order_sha=digest(g[b])))+"\n")
    assert obs.keys() == samples.keys() and len(cuts) == 27
    for sid, s, g, r in records(r109, src.RAW[:2]):
        b = g["branch"]
        if r["branch"] != b:
            continue
        a = src.RAW[0 if b == "L" else 1]
        assert sid not in pred[SHORT] and r["arm"] == r["readout_arm"] == a
        verify_record(r, s, g, obs[sid].pop("sig"), b, 72, g[b][:72])
        obs[sid]["short"] = r["score"]
        pred[SHORT][sid] = score.value(s, r)
        if s["role"] == "A":
            assert (pred[SHORT][sid][4] & ~pred[LONG][sid][4]) == 0
        for arm in (*DYNAMIC, *NEW):
            source = SHORT if choose(arm, b, obs[sid]["counts"]) else LONG
            pred[arm][sid] = pred[source][sid]
    for sid, s, _, r in records(r01, (P, M)):
        a = r["arm"]
        assert sid not in pred[a]
        score.verify(s, r, a, 192)
        pred[a][sid] = score.value(s, r)
    assert all(d.keys() == samples.keys() for d in pred.values())
    timed = rows(["latency_A"])
    assert len(timed) == 200 and all(samples[r["id"]]["role"] == "A" and
                                    samples[r["id"]]["sha256"] == r["sha256"] for r in timed)
    return samples, pred, list(obs.values()), {r["id"] for r in timed}


def costs(items, timed):
    bins = defaultdict(list)
    for r in items:
        pools = [r["role"]]
        if r["id"] in timed:
            assert r["role"] == "A"
            pools.append("latency_A")
        for pool in pools:
            for ds in (r["dataset"], "combined"):
                for side in (r["branch"], "all"):
                    bins[ds, pool, side].append(r)
    result = []
    for (ds, pool, side), group in sorted(bins.items()):
        n = len(group)
        for a in POLICIES:
            short = sum(choose(a, r["branch"], r["counts"]) for r in group)
            k = 192-120*short/n
            hist = Counter(r["counts"][a] for r in group) if a in NEW else None
            if hist is not None:
                assert short == hist[2]
            result.append(dict(dataset=ds, pool=pool, branch=side, arm=a, n=n, k72=short,
                k192=n-short, short_rate=short/n, majority=2*short > n, k_avg=k,
                lm_layer_rows_avg=28*(k+37), projected_avg=k+37,
                lm_dense_pairs_avg=28*(short*109**2+(n-short)*229**2)/n,
                varying=0 < short < n, ties=sum(r["tie"] for r in group),
                zero=hist[0] if hist is not None else None, one=hist[1] if hist is not None else None))
    return result


def draw(rows, draws, rng):
    """Move the entire two-policy vector between groups with equal L/H counts."""
    groups = paired.bucket(range(len(rows)), lambda i: rows[i]["group_id"])
    strata = defaultdict(list)
    for gid in sorted(groups):
        ix = sorted(groups[gid], key=lambda i: (rows[i]["branch"], rows[i]["id"]))
        h = sum(rows[i]["branch"] == "H" for i in ix)
        strata[len(ix)-h, h].append(ix)
    obs = np.array([[r["counts"][a] == 2 for a in NEW] for r in rows], bool)
    sim = np.empty((draws, *obs.shape), bool)
    report = []
    for (l, h), block in sorted(strata.items()):
        ix = np.array(block)
        perm = rng.permuted(np.broadcast_to(np.arange(len(ix)), (draws, len(ix))), axis=1)
        original = obs[ix]
        shifted = original[perm]
        assert np.all(shifted.sum(1) == original.sum(0))
        sim[:, ix] = shifted
        for j, a in enumerate(NEW):
            changed = shifted[..., j] != original[..., j]
            v = len(np.unique(original[..., j], axis=0))
            report.append(dict(arm=a, L=l, H=h, groups=len(ix), n=ix.size, vectors=v,
                movable=v > 1, short=int(original[..., j].sum()), moved_mean=float(changed.sum()/draws),
                unchanged_draws=int((~changed.any(axis=(1, 2))).sum())))
    return obs.T, sim.transpose(2, 0, 1), report


def simulate(rows, cal, a, c, masks, long_cut):
    """One product, one policy. Each row is a matched randomization trial."""
    sa, sc = bs._scores(rows), bs._scores(cal)
    da, ra = a
    dc, rc = c
    actual, truth, num, score = bs._observed(sa, sc, da, dc, masks)
    random, normal = np.where(ra, *sa), np.where(rc, *sc)
    k = len(cal)-len(cal)//20-1
    normal.partition(k, axis=1)
    cut = normal[:, k:k+1]
    fixed = score > long_cut
    outputs = {}
    for name, chosen, alternative in (
            ("fixed_long", fixed, random > long_cut),
            ("A", truth, random > actual["cut"]),
            ("calibration", truth, score > cut),
            ("both", truth, random > cut)):
        val = (masks & chosen).sum(axis=1)
        assert name == "fixed_long" or np.array_equal(val, num)
        z = bs._transitions(chosen, alternative, masks)
        assert np.array_equal(z[:, :, 1]-z[:, :, 2], (val-z[:, :, 0])*bs._SIGN)
        outputs[name] = val, z
    return actual["cut"], outputs


def shuffle(items, draws, seed, check=lambda: None):
    rng = np.random.Generator(np.random.PCG64(seed))
    strata, metrics, cuts = [], [], {}
    buckets = bs._index(items)
    for ds in sorted({k[0] for k in buckets}):
        products = defaultdict(dict)
        for _, product in sorted(k for k in buckets if k[0] == ds):
            check()
            bank = buckets[ds, product]
            roles = {}
            for role in ("A", "calibration"):
                vector, sims, detail = draw(bank[role], draws, rng)
                roles[role] = vector, sims
                strata.extend(dict(dataset=ds, product=product, role=role, **r) for r in detail)
            rows, cal = bank["A"], bank["calibration"]
            masks = bs._masks(rows)
            long_cut = sorted(r["long"] for r in cal)[len(cal)-len(cal)//20-1]
            for j, arm in enumerate(NEW):
                a, c = [tuple(x[j] for x in roles[role]) for role in ("A", "calibration")]
                threshold, effects = simulate(rows, cal, a, c, masks, long_cut)
                cuts[ds, product, arm] = threshold
                for mode, (value, z) in effects.items():
                    products[arm, mode][product] = masks.sum(axis=1), value, z
        for (arm, mode), by_name in products.items():
            n, num, result = (sum(x) for x in zip(*by_name.values()))
            omitted = [(key, bs._effects(num-v, result-z, n-den))
                       for key, (den, v, z) in by_name.items()]
            effects = bs._effects(num, result, n)
            for j, metric in enumerate(bs.METRICS):
                delta, den = effects[j]
                random, rescued, lost = result[:, j].T
                row = dict(dataset=ds, direction=arm, shuffle=mode, metric=metric, draws=draws,
                           n=den, observed=int(num[j]), random_mean=float(random.mean()),
                           random_median=float(np.median(random)), rescued_mean=float(rescued.mean()),
                           lost_mean=float(lost.mean()), benefit_pp=bs._pp(delta, den), **bs._tails(delta, den))
                bs._sensitivity(row, omitted, j, [])
                metrics.append(row)
    return strata, metrics, cuts


def validate(summary, details, previous, old_details, metrics, cuts):
    assert previous["split"] == "A" and previous["seed"] == 42 and previous["resamples"] == 2000
    truth = {(r["dataset"], r["arm"]): r for r in previous["quality"]}
    now = {(r["dataset"], r["arm"]): r for r in summary["quality"]}
    for key, r in now.items():
        if key[1] in CONTROLS:
            assert r == truth[key], key
    old = {(r["dataset"], r["product"]): r["thresholds"] for r in old_details["products"]}
    assert len(old) == len(details["products"]) == 27
    for r in details["products"]:
        key = r["dataset"], r["product"]
        for a in CONTROLS:
            assert r["thresholds"][a] == old[key][a]
        for a in NEW:
            assert r["thresholds"][a]["point"] == cuts[(*key, a)]
    fixed = {(r["dataset"], r["candidate"]): r["fixed_threshold"] for r in summary["pairs"]
             if r["reference"] == LONG and r["dataset"] != "equal"}
    for r in metrics:
        key = r["dataset"], r["direction"]
        q, metric = now[key], r["metric"]
        assert r["n"] == q["denominator"][metric] > 0
        if r["shuffle"] == "fixed_long":
            point = now[r["dataset"], LONG][metric]["point"] + fixed[key][metric]["point"]
            assert abs(point - 100*r["observed"]/r["n"]) < 1.e-10
        else:
            assert r["observed"] == q["numerator"][metric]
    return dict(control_rows=2*len(CONTROLS), control_thresholds=27*len(CONTROLS),
                aligned_and_shift_thresholds=len(cuts), shuffle_endpoints=len(metrics))


def main(path):
    from control import get, put
    from study import check_stop, path_for
    state = get(path)
    cfg = state["config"]
    assert cfg == config(state["name"], parent=cfg["pred"][-1], score=cfg["score"])
    assert (cfg["seed"], cfg["reps"]) == (paired.SEED, paired.REPS)
    out = path.parent/"out"
    out.mkdir()
    with (out/"choices.jsonl").open("x") as stream:
        samples, pred, items, timed = load(cfg, stream)
    cost = costs(items, timed)
    strata, metrics, cuts = shuffle(items, cfg["draws"], cfg["seed"], check_stop)
    check_stop()
    d = design()
    with (out/"cases.jsonl").open("x") as stream:
        summary, details = paired.quality(samples, pred, d, stream)
    cross = validate(summary, details, get(path_for(cfg["score"], "out/summary.json")),
                     get(path_for(cfg["score"], "out/details.json")), metrics, cuts)
    entry, = [r for r in cost if (r["arm"], r["dataset"], r["pool"], r["branch"]) ==
              (ALIGNED, "combined", "latency_A", "all")]
    assert entry["n"] == 200
    summary.update(split="A", seed=cfg["seed"], resamples=cfg["reps"], draws=cfg["draws"],
                   design=d, parents=state["receipts"], samples=state["samples"], checks=cross,
                   images=len(items), timing_majority=entry["majority"], timed_short=entry["k72"])
    for table, vals in zip(TABLES, (cost, strata, metrics), strict=True):
        put(out/(table+".json"), vals, new=True)
    paired.write(out/"details.json", details)
    paired.write(out/"summary.json", summary)


def export(tag="D118"):
    from reference_tables import Export
    from tables import ci, classes, METRICS, pair_rows
    ex = Export(tag)
    s, d = (ex.source(tag, k+".json") for k in ("summary", "details"))
    ex.add("quality", (dict(dataset=r["dataset"], arm=r["arm"], **ci(r, METRICS),
                            **{k+"_hits": r["numerator"][k] for k in paired.LIMIT},
                            **{k+"_n": r["denominator"][k] for k in paired.LIMIT}) for r in s["quality"]))
    ex.add("pairs", pair_rows(s))
    ex.add("drop_product", classes(d))
    for name in TABLES:
        ex.add(name, ex.source(tag, name+".json"))
    ex.end()


if __name__ == "__main__":
    if sys.argv[1] == "export":
        from control import lock
        with lock("timing", shared=True):
            export(*sys.argv[2:])
    else:
        main(Path(sys.argv[1]))

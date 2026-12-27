"""D05c. Development-only diagnostics of single-action R05 interventions."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np

import offsets as o
import paired as p
from paired import check


SPECS = {prefix + "_" + cut: (parent, action)
         for prefix, parent in (("sp", o.P61), ("sm", o.MERGER))
         for cut, action in zip(("rd_lr", "rd_fo"), (o.ACTIONS[1], o.ACTIONS[0]))}
TABLES = ("effects", "flows", "products", "ranks")
SIZES = dict(tiny_recall=("tiny",), recall=("tiny", "other"), fpr=("normal",))


def config():
    return dict(name="D05c", program="residual_effects.py", kind="analysis",
                decision="records/D05c.md", parents=["R01", "R05", "S05", "I05"],
                pred=["R01", "R05"], samples=["A", "calibration"], seed=42, resamples=2000,
                pairs=[[a, b] for a, (b, _) in SPECS.items()],
                targets={a: t for a, (_, t) in SPECS.items()},
                outputs=["summary.json", "audit.json", *(t + ".csv" for t in TABLES)],
                code=["offsets.py", "paired.py", "test_residual_effects.py", "RESIDUAL_EFFECTS.md"],
                reserve_bytes=100_000_000)


def registry(state, st):
    cfg = config()
    check(state["config"] == cfg and state["name"] == "D05c"
          and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
          and (p.SEED, p.REPS) == (42, 2000), "unexpected study")
    paths = [st.manifest(s) for s in cfg["samples"]]
    check(state["samples"] == {path.stem: st.sha(path) for path in paths}, "split drift")
    sources, roots, receipts = {}, {}, {}
    for tag in cfg["parents"]:
        st.check_stop()
        root, meta, status, files = st.info(tag)
        roots[tag], receipts[tag] = root.name, status["receipt"]
        check(all(meta["samples"][k] == v for k, v in state["samples"].items()), "source split drift")
        if tag in cfg["pred"]:
            sources[tag] = [s for s in files if Path(s).name == "predictions.jsonl"]
            check(sources[tag], "missing prediction source")
        else:
            dependencies = ["R01", "R05"] + (["S05"] if tag == "I05" else [])
            spec = meta["config"]
            check(spec["program"] == {"I05": "impact.py", "S05": "paired.py"}[tag]
                  and spec["pred"] == cfg["pred"] and (tag != "I05" or spec["score"] == "S05")
                  and all(meta["receipts"][k] == receipts[k] and roots[k] in meta["parents"]
                          for k in dependencies), "source lineage")
    check(state["receipts"] == receipts and state["parents"] == list(roots.values()), "receipt drift")
    summary = st.get(st.path_for("S05", "out/summary.json"))
    details = st.get(st.path_for("S05", "out/details.json"))
    check(summary["split"] == "A" and summary["seed"] == 42 and summary["resamples"] == 2000
          and all(q in summary["design"]["pairs"] for q in cfg["pairs"]), "scored comparison drift")
    with st.path_for("I05", "out/flow.csv").open(newline="") as f:
        flow = list(csv.DictReader(f))
    return p.manifests(*paths), sources, summary, details, flow


@dataclass(slots=True)
class Reading:
    action: str
    gate: tuple
    order: bytes
    selected: int
    output: tuple

    @property
    def score(self):
        return self.output[0]


def parse(r, item):
    a, u = r["arm"], r["action"]
    check((r["role"], r["id"], r["sha256"]) == (item["role"], item["id"], item["sha256"])
          and all(r[k] == item[k] for k in ("dataset", "product", "label", "tiny", "group_id") if k in r),
          "foreign sample")
    order = r["order"]
    check(r["k"] == len(order) == len(r["selected"]) == 192 and r["n"] == 576 and r["grid"] == [24, 24]
          and all(type(i) is int and 0 <= i < 576 for i in order)
          and r["selected"] == sorted(set(order)), "bad 192-row budget")
    check(r["branch"] == o.BRANCH[o.ACTIONS.index(u)] and math.isfinite(r["score"])
          and r["score"] == r["yes"] - r["no"], "action or score")
    if a in SPECS:
        b, t = SPECS[a]
        check(r["base"] == b and r["intervention"] == a[3:] and r["collapsed"] is False
              and r["residual_distance"] == (r["branch"] == "L" and u != t), "intervention drift")
    gate = tuple(r[k] for k in ("ids_hash", "mask_hash", "position_hash_full", "visual_hash", "text_rows",
                                 "branch", "signals", "maps_sha", "x", "steps", "tracks"))
    out = tuple(r[k] for k in ("score", "yes", "no", "position_hash", "hit", "defect", "coverage"))
    return Reading(u, gate, struct.pack("<192H", *order), sum(1 << i for i in order), out)


def aligned(x, y, target):
    check(x.action == y.action and x.gate == y.gate, "parent action / gate drift")
    same = x.selected == y.selected
    check(not same or x.output == y.output, "same input, inconsistent readout")
    check(y.action == target or (same and x.order == y.order), "unaffected path changed")


def read(ids, sources, stop):
    obs = {a: {} for a in (*o.ROUTERS, *SPECS)}
    for tag, paths in sources.items():
        arms = o.ROUTERS if tag == "R01" else SPECS
        for j, r in enumerate(p.records(paths)):
            if j % 10000 == 0:
                stop()
            i, a = r["id"], r["arm"]
            check(i in ids, "foreign prediction ID")
            if a not in obs:
                continue
            check(a in arms and i not in obs[a], "wrong source or duplicate prediction")
            obs[a][i] = parse(r, ids[i])
    check(all(len(v) == len(ids) for v in obs.values()), "incomplete predictions")
    for a, (b, target) in SPECS.items():
        for i in ids:
            aligned(obs[a][i], obs[b][i], target)
    return obs


@dataclass(slots=True)
class Batch:
    groups: np.ndarray
    size: np.ndarray
    action: np.ndarray
    parent: np.ndarray
    actual: np.ndarray
    same: np.ndarray
    reordered: np.ndarray


def pack(rows, obs, a):
    b, _ = SPECS[a]
    x, y = ([obs[k][r["id"]] for r in rows] for k in (a, b))
    return Batch(np.array([r["group_id"] for r in rows]),
                 np.array(["calibration" if r["role"] == "calibration" else p.label(r) for r in rows]),
                 np.array([v.action for v in y]), np.array([v.score for v in y], float),
                 np.array([v.score for v in x], float), np.array([v.selected == u.selected for v, u in zip(x, y)]),
                 np.array([v.order != u.order for v, u in zip(x, y)]))


def fit(cal, target, wc):
    """One matched action only. Keep unchanged sets, remove every copy of the held-out group."""
    use = cal.action == target
    if not np.any(use):
        return np.full(len(wc), np.nan), np.empty((len(wc), 0))
    _, inv, n = np.unique(cal.groups[use], return_inverse=True, return_counts=True)
    delta = (cal.actual - cal.parent)[use]
    sums = np.bincount(inv, weights=delta)
    w = wc[:, use]
    totals, numer = w.sum(1), w @ delta[:, None]
    stats = numer, totals, sums[inv, None], n[inv]
    return p.divide(numer[:, 0], totals), o.crossfit(stats, w, np.zeros(len(delta), int))


def infer(x, cal, target, wc):
    """Return scores and product cutoffs by draw. Never reconstruct measured scores by cancellation."""
    active, fit_rows = x.action == target, cal.action == target
    mu, loo = fit(cal, target, wc)
    adjustment = np.where(active, mu[:, None], 0.)
    scores = dict(parent=np.broadcast_to(x.parent, adjustment.shape),
                  actual=np.broadcast_to(x.actual, adjustment.shape),
                  shift=x.parent + adjustment, centered=x.actual - adjustment)
    cuts = dict(parent=p.thresholds(cal.parent, wc), actual=p.thresholds(cal.actual, wc))
    for k, base, sign in (("shift", cal.parent, 1), ("centered", cal.actual, -1)):
        if not fit_rows.any():
            cuts[k] = cuts["parent"]
            continue
        parts = []
        for i in range(0, len(wc), 128):
            w = wc[i:i+128]
            s = np.broadcast_to(base, w.shape).copy()
            s[:, fit_rows] += sign * loo[i:i+128]
            parts.append(o.row_quantiles(s, w))
        cuts[k] = np.concatenate(parts)
    return mu, scores, cuts


def counts(x, w, scores, cuts, target):
    """Every column is an alarm count. Missing estimates matter only at positive weight."""
    series, point = {}, {}
    active = x.action == target
    den = {}
    for endpoint, names in SIZES.items():
        weight = w * np.isin(x.size, names)
        den[endpoint] = weight.sum(1)
        for k, s in scores.items():
            for policy in ("fixed", "own"):
                t = cuts["parent" if policy == "fixed" else k]
                valid = np.isfinite(s) & np.isfinite(t)[:, None]
                flags = s > t[:, None]
                values = (weight * flags).sum(1).astype(float)
                values[(weight * ~valid).any(1)] = np.nan
                series[endpoint, policy, k] = values
                if k == "actual":
                    change = weight * (flags.astype(int) - (x.parent > cuts["parent"][:, None]))
                    series[endpoint, policy, "active"] = change[:, active].sum(1)
                    series[endpoint, policy, "other"] = change[:, ~active].sum(1)
                point[policy, k] = np.where(valid[0], flags[0].astype(int), -1)
        series[endpoint, "own", "cross"] = (weight * (x.parent > cuts["actual"][:, None])).sum(1)
    return den, series, point


def interval_fields(name, v):
    stats = p.interval(v)
    if stats["point"] is None:
        stats["lo"] = stats["hi"] = None
    return {name + "_" + k: value for k, value in stats.items()}


def rank_row(head, d, left, right=None):
    """Pairwise rank changes excluding comparisons within one original group."""
    ii = np.flatnonzero(left)
    if right is None:
        jj = ii
        a, b = np.triu_indices(len(ii), 1)
        i, j = ii[a], ii[b]
    else:
        jj = np.flatnonzero(right)
        i, j = np.repeat(ii, len(jj)), np.tile(jj, len(ii))
    keep = d.groups[i] != d.groups[j]
    i, j = i[keep], j[keep]
    y = np.sign(d.parent[i] - d.parent[j])
    z = np.sign(d.actual[i] - d.actual[j])
    n, u, v = len(y), int(np.count_nonzero(y)), int(np.count_nonzero(z))
    same = int((y*z > 0).sum())
    flip = int((y*z < 0).sum())
    wins = lambda q: float((q > 0).sum() + (q == 0).sum()/2)/n if n and right is not None else None
    return dict(**head, n_left=len(ii), n_right=len(jj), groups=len(set(d.groups[np.union1d(ii, jj)])),
                pairs=n, concordant=same, reversed=flip, tied_both=int(((y == 0) & (z == 0)).sum()),
                tied_parent_only=v-same-flip, tied_actual_only=u-same-flip,
                tau_b=(same-flip)/math.sqrt(u*v) if u*v else None,
                parent_win=wins(y), actual_win=wins(z))


def ranks(head, x, c, target):
    use = x.action == target
    normal = use & (x.size == "normal")
    yield rank_row(dict(**head, contrast="cal"), c, c.action == target)
    yield rank_row(dict(**head, contrast="A_normal"), x, normal)
    for name in ("tiny_recall", "recall"):
        yield rank_row(dict(**head, contrast=name), x, use & np.isin(x.size, SIZES[name]), normal)


def product_row(head, x, c, target, wc, mu, cuts):
    use, a = c.action == target, x.action == target
    ny, nz = c.parent[use], c.actual[use]
    n = len(ny)
    g = len(set(c.groups[use]))
    row = dict(**head, cal=len(use), cal_target=n, groups_target=g, A_target=int(a.sum()),
               identified=g >= 2 or (not n and not a.any()),
               target_changed_set=int((~c.same & use).sum()), target_changed_score=int((ny != nz).sum()),
               **interval_fields("mu", mu), **interval_fields("cut_delta", cuts["actual"]-cuts["parent"]))
    normal = a & (x.size == "normal")
    row.update(A_normal_target=int(normal.sum()), A_normal_groups=len(set(x.groups[normal])),
               A_normal_delta=float(np.mean((x.actual-x.parent)[normal])) if normal.any() else None,
               A_normal_parent=int((x.parent[normal] > cuts["parent"][0]).sum()),
               A_normal_fixed=int((x.actual[normal] > cuts["parent"][0]).sum()),
               A_normal_own=int((x.actual[normal] > cuts["actual"][0]).sum()))
    for key, cut in cuts.items():
        row["cut_" + key] = float(cut[0]) if np.isfinite(cut[0]) else None
    for key, s in (("parent", c.parent), ("actual", c.actual)):
        t = cuts[key][0]
        row[key + "_ties"] = int((s == t).sum())
        row[key + "_target_ties"] = int(((s == t) & use).sum())
        row[key + "_target_above"] = int(((s > t) & use).sum())
        q = p.thresholds(s[use], wc[:, use]) if n else np.full(len(wc), np.nan)
        row[key + "_q95"] = float(q[0]) if n else None
        row[key + "_median"] = float(np.median(s[use])) if n else None
        if key == "parent":
            old = q
    row.update(interval_fields("excess", q - old - mu))
    row["width_delta"] = (float(q[0] - old[0] - np.median(nz) + np.median(ny)) if n else None)
    row["sd_delta"] = float(np.std(nz-ny)) if n else None
    return row

def flows(head, d, target, cuts):
    """The bit order is parent@parent, actual@parent, parent@actual, actual@actual."""
    ty, tz = cuts["parent"][0], cuts["actual"][0]
    groups, rows = defaultdict(set), defaultdict(Counter)
    for i, (s, a) in enumerate(zip(d.size, d.action)):
        y, z = d.parent[i], d.actual[i]
        bits = tuple(map(int, (y > ty, z > ty, y > tz, z > tz)))
        b, f, _, r = bits
        key = (s, a, int(d.same[i]), "".join(map(str, bits)))
        groups[key].add(d.groups[i])
        positive = s in ("tiny", "other")
        rescued, lost = b != r and r == positive, b != r and b == positive
        rows[key].update(images=1, order_change=int(d.reordered[i]), set_change=int(not d.same[i]),
                         score_change=int(y != z), alarm=r, ref_alarm=b, rescued=int(rescued), lost=int(lost),
                         same_set_lost=int(d.same[i] and lost), same_set_rescued=int(d.same[i] and rescued),
                         fixed_alarm_flip=int(f != b), threshold_effect=int(f != r),
                         threshold_only_flip=int(f == b != r), threshold_canceled=int(f != b == r))
    for key, v in sorted(rows.items()):
        size, action, same, bits = key
        yield dict(**head, size=size, action=action, affected=int(action == target),
                   same_set=same, bits=bits, groups=len(groups[key]), **v)


def part(head, x, c, w, wc, tables):
    target = head["target"]
    mu, scores, cuts = infer(x, c, target, wc)
    row = product_row(head, x, c, target, wc, mu, cuts)
    tables["products"].append(row)
    tables["ranks"].extend(ranks(head, x, c, target))
    for d in (x, c):
        tables["flows"].extend(flows(head, d, target, cuts))
    den, series, point = counts(x, w, scores, cuts, target)
    return row["identified"], den, series, point, x.size


def effects(head, parts):
    # Keep a single fixed product population in every contrast and every draw.
    size = np.concatenate([part[4] for part in parts])
    alarm = {k: np.concatenate([part[3][k] for part in parts]) for k in parts[0][3]}
    for m, sizes in SIZES.items():
        mask = np.isin(size, sizes)
        den = sum(part[1][m] for part in parts)
        check(den[0] == mask.sum(), "endpoint population")
        for policy in ("fixed", "own"):
            def rate(k):
                return 100*p.divide(sum(part[2][m, policy, k] for part in parts), den)
            y, s, d, z = map(rate, ("parent", "shift", "centered", "actual"))
            baseline = alarm[policy, "parent"][mask]
            actual = alarm[policy, "actual"][mask]
            improve = int(m != "fpr")
            row = dict(**head, endpoint=m, policy=policy, n=int(den[0]), products=len(parts),
                       parent_calls=int(baseline.sum()), actual_calls=int(actual.sum()),
                       rescued=int(((actual != baseline) & (actual == improve)).sum()),
                       lost=int(((actual != baseline) & (baseline == improve)).sum()))
            for k in ("shift", "centered"):
                replay = alarm[policy, k][mask]
                ok = bool(np.all(replay >= 0))
                flips = replay != baseline
                row[k + "_calls"] = int(replay.sum()) if ok else None
                row[k + "_repeated_rescued"] = int((flips & (replay == actual) &
                                                     (actual == improve)).sum()) if ok else None
                row[k + "_repeated_lost"] = int((flips & (replay == actual) &
                                                  (baseline == improve)).sum()) if ok else None
            # All effects except the first two rates are differences in pp.
            active = rate("active")
            values = dict(parent_rate=y, actual_rate=z, actual=z-y, shift=s-y, centered=d-y,
                          after_shift=z-s, after_centered=z-d, interaction=(z-s)-(d-y),
                          target_net=active, other_net=rate("other"))
            if policy == "own":
                fixed = 100*p.divide(sum(part[2][m, "fixed", "actual"] for part in parts), den)
                crossed = rate("cross")
                values.update(cut_on_parent=crossed-y, cut_on_actual=z-fixed,
                              score_on_new_cut=z-crossed, cut_score_interaction=(z-fixed)-(crossed-y))
            for name, v in values.items():
                row.update(interval_fields(name, v))
            yield row


def analyze(ids, obs, stop=lambda: None):
    re, rc = map(np.random.default_rng, np.random.SeedSequence(p.SEED).spawn(2))
    groups = p.bucket(sorted(ids.values(), key=lambda r: r["id"]), lambda r: (*p.product(r), r["role"]))
    tables = {k: [] for k in TABLES}
    for ds in sorted({k[0] for k in groups if k[2] == "A"}):
        parts = defaultdict(list)
        for database, prod, role in sorted(groups):
            if database != ds or role != "A":
                continue
            stop()
            rows, cal = groups[ds, prod, "A"], groups[ds, prod, "calibration"]
            w, wc = p.weights(rows, re)[0][:p.BASE], p.weights(cal, rc)[0][:p.BASE]
            for a, (b, t) in SPECS.items():
                head = dict(dataset=ds, candidate=a, reference=b, product=prod, target=t)
                parts[a].append(part(head, pack(rows, obs, a), pack(cal, obs, a), w, wc, tables))
        for a, (b, t) in SPECS.items():
            head = dict(dataset=ds, candidate=a, reference=b, target=t)
            tables["effects"].extend(effects(dict(**head, scope="all"), parts[a]))
            supported = [v for v in parts[a] if v[0]]
            if 0 < len(supported) < len(parts[a]):
                tables["effects"].extend(effects(dict(**head, scope="identified"), supported))
    return tables


def verify(tables, summary, details, flow):
    def key(r):
        return r["dataset"], r["candidate"], r["reference"]

    truth = {key(q): q for q in summary["pairs"] if q["dataset"] != "equal"}
    cuts = {(q["dataset"], q["product"]): q for q in details["products"]}
    for q in tables["products"]:
        z = cuts[q["dataset"], q["product"]]
        check(q["cal"] == z["calibration"] and
              all(q["cut_" + k] == z["thresholds"][q[a]]["point"]
                  for k, a in (("parent", "reference"), ("actual", "candidate"))), "S05 cutoff drift")
    passed = 0
    for q in tables["effects"]:
        if q["scope"] != "all":
            continue
        t = truth[key(q)]
        m = q["endpoint"]
        if q["policy"] == "own":
            check(all(q[k] == v for k, v in t["transitions"][m].items()), "S05 transition drift")
            delta = t[m]
        else:
            delta = t["fixed_threshold"][m]
        check(all(q["actual_" + k] == v for k, v in delta.items()), "S05 paired interval drift")
        passed += 1
    fields = ("images", "order_change", "set_change", "score_change", "alarm", "ref_alarm",
              "rescued", "lost", "same_set_lost", "same_set_rescued", "fixed_alarm_flip",
              "threshold_effect", "threshold_only_flip", "threshold_canceled")
    totals = defaultdict(Counter)
    for q in tables["flows"]:
        totals[key(q), q["size"]].update({k: q[k] for k in fields})
    pairs = config()["pairs"]
    expected = {(key(q), q["size"]): {k: int(q[k]) for k in fields}
                for q in flow if [q["candidate"], q["reference"]] in pairs}
    check(totals == expected and len(totals) > 0, "I05 flow drift")
    check(passed == len(SPECS)*len(SIZES)*2*2, "expected both datasets and policies")
    return dict(S05_intervals=passed, S05_cutoffs=2*len(tables["products"]), I05_rows=len(totals))


def main(path):
    import study as st
    state = st.get(path)
    ids, sources, summary, details, flow = registry(state, st)
    obs = read(ids, sources, st.check_stop)
    tables = analyze(ids, obs, st.check_stop)
    audit = verify(tables, summary, details, flow)
    out = path.parent / "out"
    out.mkdir()
    for name, rows in tables.items():
        with (out / (name + ".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    p.write(out / "summary.json", dict(split="A", seed=p.SEED, resamples=p.REPS, mechanism_only=True,
            rows={k: len(v) for k, v in tables.items()},
            unidentified=[{k: q[k] for k in ("dataset", "candidate", "product")}
                          for q in tables["products"] if not q["identified"]], **audit))
    p.write(out / "audit.json", dict(samples=state["samples"], parents=state["parents"],
            receipts=state["receipts"], config_hash=state["config_hash"], readings=len(obs)*len(ids),
            outputs=[p.digest(out / n) for n in config()["outputs"] if n != "audit.json"]))
    print("D05c matched", audit, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))


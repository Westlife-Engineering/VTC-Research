"""D54. Exhaust all single middle-donor removals without exporting counterfactual predictions."""
from __future__ import annotations

from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np

import binary_inputs as bi
from control import R, digest, get, sha
import gate_replay as gate
import map_store as maps
import paired
import query_library as q
import reference_gate as ref
from runio import grouped, product, rows
from study import check_stop, info, manifest, path_for
from tables import output


PARENTS = ["R01", "G06", "D09", "Q09"]
MODES = ("parent", "search", "fit", "both")
OUTPUTS = ["donors.csv", "effects.csv", "ranges.csv", "alignment.csv", "summary.json", "audit.json"]
CUT = gate.old.RISK_THRESHOLD
EPS = ref.GAP


def config():
    code = ["binary_inputs.py", "binary_gate.py", "gate_replay.py", "paired.py", "switches.py",
            "query_library.py", "map_store.py", "reference_gate.py", "support_pairs.py",
            "refs.py", "tables.py", "test_drop_reference.py", "DROP_REFERENCE.md"]
    return dict(name="D54", program="drop_reference.py", decision="records/D54.md", kind="analysis",
                parents=PARENTS, pred=["R01", "G06"], samples=["support", "A", "calibration"],
                code=code, reserve_bytes=500_000_000, outputs=OUTPUTS)


def remove(full, d, peaks, omit=None, audit=False):
    """Return n full four-channel maps, one for each removed reference image."""
    n = len(d)
    assert n >= 3 and d.shape == (n, 3, 576, 4) and full.shape == (4, 576)
    assert d.dtype == full.dtype == np.float32 and np.isfinite(full).all()
    assert len(set(peaks)) == 2 and min(peaks) >= 0 and max(peaks) < 576
    if omit is not None:
        assert 0 <= omit < n and np.isposinf(d[omit]).all()
    assert not np.isnan(d).any() and d.min() >= 0 and np.count_nonzero(d > 2) == int(omit is not None)*3*2304
    best = d.min(0)
    assert np.array_equal(best.max(-1), full[1:])
    tied = d == best
    sole = tied & (tied.sum(0) == 1)
    # For a tie no single removal changes the minimum. Only mask unique winners.
    alt = np.where(sole, np.float32(np.inf), d).min(0)
    assert np.isfinite(alt).all() and np.array_equal(alt > best, sole.any(0))
    raw = np.broadcast_to(full, (n, 4, 576)).copy()
    raw[:, 1:] = np.where(sole, alt, best).max(-1)
    assert (raw >= full).all()
    if omit is not None:
        assert np.array_equal(raw[omit], full)
    if audit:
        for i in range(n):
            available = [j for j in range(n) if j != i and j != omit]
            assert len(available) == n-1-int(omit is not None and i != omit)
            assert np.array_equal(raw[i, 1:], q.pool(d, available))
    rise = raw[:, 1:].astype(float) - full[1:]
    changed = rise > 0
    assert not (changed & ~sole.any(-1)).any()
    values = dict(wins=tied.sum((1, 2, 3)), unique=sole.sum((1, 2, 3)),
                  peak_wins=tied[:, :, peaks, :].sum((1, 2, 3)),
                  peak_unique=sole[:, :, peaks, :].sum((1, 2, 3)),
                  raised=changed.sum((1, 2)), raised_peaks=changed[:, :, peaks].sum((1, 2)),
                  map_changed=changed.any((1, 2)).astype(int), rise=rise.sum((1, 2)))
    assert values["unique"].sum() <= 6912 <= values["wins"].sum()
    assert values["peak_unique"].sum() <= 24 <= values["peak_wins"].sum()
    return raw, values


def peaks_of(full, fit):
    field = gate.old.standardize(full[None].astype(float), fit["layers"]).mean(1)[0]
    return np.argsort(-field, kind="stable")[:2]


def stack_fits(fits):
    return {key: tuple(np.concatenate(parts, axis=0)
                       for parts in zip(*(v[key] for v in fits), strict=True))
            for key in ("layers", "PKB0131")}


def risk(x, fit):
    field = gate.old.standardize(x, fit["layers"]).mean(1)
    assert field.shape[1] == 576
    # The same two sorted values and C-order mean as binary_gate._risk.
    top = np.partition(field, -2, axis=1)[:, -2:]
    assert (top[:, 0] <= top[:, 1]).all()
    avg = field.mean(1)
    raw = 1.375*top.mean(1) + (-0.375)*top[:, 1:].mean(1) - (-0.0625)*avg
    value = gate.old.standardize(raw, fit["PKB0131"]) / gate.old.MAD_TO_SD
    assert np.isfinite(value).all()
    return value, np.column_stack((top, avg))


def crossed(full, dropped, anchor, fitted, stack, audit=False):
    """Risk axes [original, query deletion, fit deletion, both] x donor."""
    x = full[None].astype(float)
    y = dropped.astype(float)
    assert len(y) == len(fitted) and (y >= x).all() and (y[:, 0] == full[0]).all()
    parent, old = risk(x, anchor)
    search, new = risk(y, anchor)
    fit, refit = risk(x, stack)
    both, final = risk(y, stack)
    assert (new+EPS >= old).all() and (final+EPS >= refit).all()
    assert (search+EPS >= parent).all() and (both+EPS >= fit).all()
    result = np.stack([np.full_like(search, parent[0]), search, fit, both])
    same = (x == y).all((1, 2))
    assert np.all(search[same] == parent[0]) and np.all(fit[same] == both[same])
    for a, b in ((0, 1), (2, 3)):
        reverse = (result[a] >= CUT) & (result[b] < CUT)
        assert np.all(np.abs(result[[a, b]][:, reverse] - CUT) <= EPS)
    if audit:
        for j, source in enumerate(fitted):
            for mode, (data, model) in enumerate(((full, anchor), (dropped[j], anchor),
                                                  (full, source), (dropped[j], source))):
                branch, _, signals = ref.route(data, model)
                assert result[mode, j] == signals["PKB0131"]
                assert (result[mode, j] >= CUT) == (branch == "H")
    return result, dict(second_rise=new[:, 0]-old[0, 0], max_rise=new[:, 1]-old[0, 1],
                        mean_rise=new[:, 2]-old[0, 2])


def train(normal, taps):
    n = len(normal)
    assert normal.shape == (n, 4, 576) and normal.dtype == np.float32
    assert len(taps) == 3 and all(v.shape == (n, n, 2304) for v in taps)
    anchors = {b: ref.estimate(normal[:, idx]) for b, idx in ref.bg.KEEP.items()}
    values = np.empty((n, n, 4, 576), dtype=np.float32)
    stats = Counter()
    for i, raw in enumerate(normal):
        distances = np.stack([x[i] for x in taps], axis=1).reshape(n, 3, 576, 4)
        values[:, i], use = remove(raw, distances, peaks_of(raw, anchors["p"]), i, audit=i < 2)
        stats.update(use)
    assert np.all(values[:, :, 0] == normal[:, 0])
    fits = [ref.estimate(v) for v in values]
    signatures = [gate.sha_array(v) for v in values]
    return (anchors, fits, stack_fits(fits)), dict(stats), signatures


def thresholds(scores):
    """Product-wise strict order statistic along the calibration-image axis."""
    n = scores.shape[-1]
    assert n and np.isfinite(scores).all()
    index = n-n//20-1
    cuts = np.partition(scores, index, axis=-1)[..., index]
    below = (scores < cuts[..., None]).sum(-1)
    above = (scores > cuts[..., None]).sum(-1)
    assert (below <= index).all() and (above <= n//20).all()
    return cuts


def masks(samples):
    role = np.array([x["role"] == "A" for x in samples])
    y = np.array([bool(x["label"]) for x in samples])
    tiny = np.array([bool(x["tiny"]) for x in samples])
    assert role.any() and (~role).any() and not (y & ~role).any() and not (tiny & ~y).any()
    return dict(A=role, normal=role & ~y, anomaly=y, tiny=tiny, other=y & ~tiny, calibration=~role), y


def outcomes(samples, risks, actions, changed_set):
    """One vectorized (four modes x n donors) evaluation per product and denominator."""
    groups, truth = masks(samples)
    assert actions.shape == (2, len(samples)) and risks.ndim == 3 and risks.shape[::2] == (4, len(samples))
    assert np.isfinite(actions).all() and np.isfinite(risks).all() and (risks[0] == risks[0, 0]).all()
    high = risks >= CUT
    switched = high != high[0, 0]
    scores = np.where(high, actions[1], actions[0])
    cal = scores[:, :, groups["calibration"]]
    cuts = thresholds(cal)
    parent_cut = float(cuts[0, 0])
    assert parent_cut == paired.thresholds(cal[0, 0], np.ones((1, cal.shape[-1]), dtype=int))[0]
    fixed = scores > parent_cut
    alarm = scores > cuts[..., None]
    base = fixed[0, 0]
    assert np.all(alarm[0] == base)
    delta = scores != scores[0, 0]
    assert not (delta & ~switched).any()
    output_rows = {}
    flipped = alarm != base
    moved = fixed != base
    boundary = np.abs(risks-CUT) <= EPS
    for name, mask in groups.items():
        def count(a):
            return a[:, :, mask].sum(-1)
        row = dict(images=int(mask.sum()), groups=len({s["group_id"] for s, use in zip(samples, mask) if use}),
                   high=count(high), changed=count(switched), up=count(switched & high),
                   down=count(switched & ~high), near_cut=count(boundary),
                   set_changed=count(switched & changed_set), score_changed=count(delta),
                   risk_delta=((risks-risks[0, 0])[:, :, mask]).sum(-1),
                   vs_search=count(high != high[1]), vs_fit=count(high != high[2]),
                   ties=count(scores == cuts[..., None]), parent_ties=count(scores == parent_cut),
                   alarms=count(alarm), fixed_alarms=count(fixed), flips=count(flipped),
                   fixed_flips=count(moved), threshold_only=count(flipped & ~moved),
                   unchanged_gate_flips=count(flipped & ~switched), unchanged_score_flips=count(flipped & ~delta),
                   threshold_reversed=count(moved & ~flipped), threshold_changed=count(alarm != fixed),
                   threshold=cuts, parent_threshold=parent_cut)
        for prefix, final in (("", alarm), ("fixed_", fixed)):
            row[prefix+"rescued"] = count((final != base) & (final == truth))
            row[prefix+"lost"] = count((final != base) & (final != truth))
            assert np.array_equal(row[prefix+"rescued"]+row[prefix+"lost"], row[prefix+"flips"])
        assert (row["changed"] == row["up"] + row["down"]).all()
        assert (row["flips"] == row["fixed_flips"] + row["threshold_only"] - row["threshold_reversed"]).all()
        assert (row["unchanged_gate_flips"] <= row["unchanged_score_flips"]).all()
        assert (row["unchanged_score_flips"] <= row["threshold_only"]).all()
        assert (row["down"][1] <= row["near_cut"][1]).all()
        output_rows[name] = row
    return output_rows

def summarize(key, ids, records, support):
    """Only compact vectors are retained between Q09 reads."""
    dataset, prod = key.split("/", 1)
    n = len(ids)
    samples, values, actions, differs, usage = zip(*records, strict=True)
    risks = np.stack(values, axis=-1)
    assert risks.shape == (4, n, len(records))
    results = outcomes(samples, risks, np.asarray(actions, dtype=float).T, np.array(differs))
    subsets, _ = masks(samples)
    stats = {}
    stacked = {k: np.stack([x[k] for x in usage]) for k in usage[0]}
    for size, ix in subsets.items():
        stats[size] = {k: v[ix].sum(0) for k, v in stacked.items()}
    stats["support"] = support
    effects, donors = [], []
    for j, sid in enumerate(ids):
        meta = dict(dataset=dataset, product=prod, donor=j, id=sid, references=n)
        for size, counts in stats.items():
            m = n if size == "support" else results[size]["images"]
            use = {k: v[j].item() if m else None for k, v in counts.items()}
            if m:
                assert 0 <= use["raised"] <= use["unique"] <= use["wins"] <= m*6912
                assert 0 <= use["raised_peaks"] <= use["peak_unique"] <= use["peak_wins"] <= m*24
            donors.append(dict(**meta, size=size, images=m, **use))
        for size, values_by_key in results.items():
            base = int(values_by_key["alarms"][0, j])
            for mode, arm in enumerate(MODES):
                result = {k: x[mode, j].item() if isinstance(x, np.ndarray) else x
                          for k, x in values_by_key.items()}
                result.update(net=result["alarms"]-base, fixed_net=result["fixed_alarms"]-base)
                if size in ("tiny", "other", "anomaly", "normal", "calibration"):
                    sign = -1 if size in ("normal", "calibration") else 1
                    assert result["net"] == sign*(result["rescued"]-result["lost"])
                    assert result["fixed_net"] == sign*(result["fixed_rescued"]-result["fixed_lost"])
                if not result["images"]:
                    result = {k: v if k in ("groups", "images") else None for k, v in result.items()}
                effects.append(dict(**meta, size=size, mode=arm, **result))
    return donors, effects


def ranges(effects):
    """A library-wide counterfactual changes just one product. Never sum n repeated denominators."""
    grouped_rows = defaultdict(list)
    totals = Counter()
    for v in effects:
        base = v["dataset"], v["size"]
        if v["mode"] == "parent" and v["donor"] == 0:
            totals[base] += v["images"]
        for p in (v["product"], "ALL"):
            grouped_rows[(*base, p, v["mode"])].append(v)
    report = []
    for (dataset, size, prod, mode), group in sorted(grouped_rows.items()):
        valid = [r for r in group if r["images"]]
        denominator = totals[dataset, size] if prod == "ALL" else group[0]["images"]
        row = dict(dataset=dataset, product=prod, size=size, mode=mode, images=denominator,
                   references=len(group), eligible=len(valid), missing=len(group)-len(valid))
        for name in ("changed", "score_changed", "flips", "fixed_flips", "threshold_only",
                     "unchanged_gate_flips", "rescued", "lost", "net", "fixed_net"):
            counts = [r[name] for r in valid]
            row["zero_"+name] = counts.count(0) if counts else None
            row["min_"+name] = min(counts) if counts else None
            row["max_"+name] = max(counts) if counts else None
            row["max_abs_"+name+"_pp"] = 100*max(map(abs, counts))/denominator if counts else None
        row["same_threshold"] = sum(r["threshold"] == r["parent_threshold"] for r in valid) if valid else None
        report.append(row)
    return report


def alignment(donors, effects):
    """Maximizer overlap includes every tied donor. Do not break ties by arm outcome."""
    dims = ("dataset", "product", "size")
    index = lambda r: tuple(r[k] for k in dims)
    uses = paired.bucket((r for r in donors if r["size"] in ("A", "calibration")), index)
    actions = paired.bucket((r for r in effects if r["size"] in ("A", "calibration")), index)
    result = []
    for key, rows_ in sorted(uses.items()):
        frequency = {x["donor"]: x for x in rows_}
        pairs = paired.bucket(actions[key], lambda r: r["mode"])
        for mode in ("search", "fit", "both"):
            by_id = {x["donor"]: x for x in pairs[mode]}
            assert frequency.keys() == by_id.keys()
            r = dict(zip(dims, key, strict=True), mode=mode, references=len(by_id))
            for outcome in ("changed", "flips"):
                biggest = max(v[outcome] for v in by_id.values())
                maxima = {i for i, v in by_id.items() if v[outcome] == biggest}
                r["max_"+outcome] = biggest
                r["zero_"+outcome] = sum(x[outcome] == 0 for x in by_id.values())
                r["leaders_"+outcome] = len(maxima) if biggest else 0
                for name in ("wins", "unique", "peak_unique", "raised"):
                    peak = max(v[name] for v in frequency.values())
                    common = {i for i, v in frequency.items() if v[name] == peak}
                    r["leaders_"+name] = len(common) if peak else 0
                    r[name+"_"+outcome+"_overlap"] = len(common & maxima) if biggest and peak else None
            result.append(r)
    return result


def registry(state):
    cfg = state["config"]
    expected = config()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert all(cfg[k] == v for k, v in expected.items() if k not in ("code", "reserve_bytes"))
    assert set(expected["code"]) <= set(cfg["code"])
    runs = {tag: info(tag) for tag in PARENTS}
    assert [r[0].name for r in runs.values()] == state["parents"]
    assert {tag: r[2]["receipt"] for tag, r in runs.items()} == state["receipts"]
    assert state["samples"] == {role: sha(manifest(role)) for role in cfg["samples"]}
    assert runs["D09"][1]["samples"] == {"support": state["samples"]["support"]}
    assert runs["Q09"][1]["samples"] == state["samples"]
    return runs


def prepare(index, d09_state):
    stamps, certified, receipt = q._banks()
    assert d09_state["receipts"] == {"R00a1": receipt}
    report = get(path_for("D09", "out/summary.json"))
    assert report["certificate"] == sha(R / "bank/certified.json")
    catalog = grouped(rows(["support"]))
    assert set(catalog) == set(report["products"]) == set(stamps) == set(certified)
    params, checks = {}, {}
    for key, records in catalog.items():
        check_stop()
        stamp, proof = stamps[key], report["products"][key]
        folder = R / "bank" / key
        n = len(records)
        assert n == proof["n"] == stamp["images"] and n in (12, 32)
        assert sha(folder/"normal.npy") == certified[key] == stamp["normal"] == proof["normal"]
        assert sha(folder/"verified.json") == proof["source"] == stamp["stamp"]
        bank = get(folder/"verified.json")
        assert bank["product"] == key and bank["keyset"] == proof["keyset"]
        ids = [r["id"] for r in records]
        for i, (item, source) in enumerate(zip(records, bank["refs"], strict=True)):
            x = index[item["id"]]
            assert item["id"] == source["id"] and item["role"] == x["role"] == "support"
            assert item["label"] == 0 and item["sha256"] == source["image"] == x["image"]
            assert x["visual"] == source["visual_hash"] and x["key"] == key
            assert x["n"] == n and x["support_index"] == i and x["maxima"] is None
        normal = np.load(folder/"normal.npy", allow_pickle=False)
        pairfile = folder/"loo_pairs.npy"
        assert sha(pairfile) == stamp["files"]["loo_pairs.npy"]["sha"]
        pairs = np.load(pairfile, allow_pickle=False)
        assert pairs.shape == (n, n, 576) and (pairs[np.arange(n), np.arange(n)] == 2).all()
        assert np.array_equal(pairs.min(1), normal[:, 0])
        taps = []
        for t in maps.TAPS:
            path = path_for("D09", f"out/{key}/tap{t}.npy")
            assert sha(path) == proof["taps"][str(t)]["sha"]
            taps.append(np.load(path, allow_pickle=False))
        model, stats, signatures = train(normal, taps)
        params[key] = ids, model, stats
        checks[key] = dict(n=n, ids=digest(ids), normal=proof["normal"], removed=signatures,
                           fits=digest([ref.as_list(f) for f in model[1]]))
    assert Counter(v["n"] for v in checks.values()) == {32: 26, 12: 1}
    return params, checks


def query(item, group, gates, row, sim, model, audit):
    anchors, fits, stack = model
    assert row["key"] == product(item) and row["visual"] == group[bi.LOW]["visual_hash"]
    assert row["n"] == len(sim) == len(fits) and row["support_index"] is None
    full = maps.expand(sim)
    original = ref.check_anchors(full, anchors, gates)
    assert gate.sha_array(full) == row["maps"]
    parent = ref.emit(q.PARENT, full, anchors["p"], group)
    assert all(gates["p"][k] == v for k, v in parent.items())
    d = (np.float32(1)-np.clip(sim[:, 576:], -1., 1.)).reshape(len(sim), 3, 576, 4)
    dropped, use = remove(full, d, peaks_of(full, anchors["p"]), audit=audit)
    scores, rises = crossed(full, dropped, anchors["p"], fits, stack, audit)
    assert np.all(scores[0] == original)
    low, high = group[bi.LOW], group[bi.HIGH]
    assert (high if original >= CUT else low)["score"] == parent["score"]
    return item, scores, (low["score"], high["score"]), low["selected"] != high["selected"], {**use, **rises}


def baseline(effects):
    counts = defaultdict(dict)
    for r in effects:
        if r["mode"] == "parent" and r["donor"] == 0:
            assert r["changed"] in (0, None) and r["flips"] in (0, None)
            names = counts[r["dataset"]]
            values = names.setdefault(r["size"], [0, 0])
            values[0] += r["images"]
            values[1] += r["alarms"] or 0
    for dataset, expected in (("VisA", [1516, 6932, 506, 842, 674, 232, 450, 23]),
                              ("MVTec", [865, 2908, 60, 629, 236, 43, 436, 6])):
        group = counts[dataset]
        labels = ("tiny", "anomaly", "normal")
        assert [group[k][0] for k in ("A", "calibration", *labels)] + [group[k][1] for k in labels] == expected
    return dict(counts)


def main(path):
    state = get(path)
    runs = registry(state)
    seen = Counter()
    records = defaultdict(list)
    with maps.Evidence("Q09") as evidence:
        models, checks = prepare(evidence.index, runs["D09"][1])
        for i, (item, group, gates) in enumerate(bi.sources(state), 1):
            if i % 250 == 0:
                check_stop()
                print(i, flush=True)
            key = product(item)
            role = item["role"]
            sim = evidence.read(item, full=True)["maxima"]
            records[key].append(query(item, group, gates, evidence.index[item["id"]], sim, models[key][1],
                                      audit=not seen[key, role]))
            seen[key, role] += 1
    assert set(records) == set(models) and sum(seen.values()) == 12221 and len(seen) == 54
    folder = path.parent/"out"
    folder.mkdir()
    donors, effects = [], []
    for key, (ids, _, support) in models.items():
        check_stop()
        assert seen[key, "A"] and seen[key, "calibration"]
        rows1, rows2 = summarize(key, ids, records.pop(key), support)
        donors.extend(rows1)
        effects.extend(rows2)
    assert len(effects) == 844*4*6 and len(donors) == 844*7
    report = ranges(effects)
    original = baseline(effects)
    output(folder, "donors", donors)
    output(folder, "alignment", alignment(donors, effects))
    for row in effects:
        for field in ("threshold", "parent_threshold"):
            if row[field] is not None:
                row[field] = repr(row[field])
    output(folder, "effects", effects)
    output(folder, "ranges", report)
    paired.write(folder/"summary.json", dict(parent=q.PARENT, baseline=original, modes=MODES,
                 products=checks, epsilon=EPS, high_cut=CUT, images=12221, donors=844,
                 support_probe_deletions=2*844, query_probe_deletions=2*844, new_forwards=0))
    paired.write(folder/"audit.json", dict(inputs=state["receipts"], samples=state["samples"],
                 outputs={p.name: sha(p) for p in folder.iterdir()}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

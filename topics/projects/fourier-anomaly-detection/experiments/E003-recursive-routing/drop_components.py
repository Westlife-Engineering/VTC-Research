"""D61. Decompose a single middle-donor removal into query, relative scales and support effects."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from itertools import product as cartesian
import os
from pathlib import Path
import sys

import numpy as np

import drop_reference as dr
import pair_removal as witness
from control import R, get, sha
from runio import product
from study import check_stop, info, manifest, path_for
from tables import output


PARENTS = [*dr.PARENTS, "D54"]
OUTPUTS = ["components.csv", "effects.csv", "interactions.csv", "summary.csv", "summary.json", "audit.json"]
K = dr.CUT * dr.gate.old.MAD_TO_SD
FLOOR = dr.gate.old.MAD_FLOOR
NAMES = ("0", "1", "center", "mad")
CASES = list(cartesian(range(2), range(2), NAMES))
MODES = [f"q{q}w{w}n{n}" for q, w, n in CASES]
D54 = [CASES.index((q, w, str(w))) for w in range(2) for q in range(2)]


def config():
    base = dr.config()
    return dict(base, name="D61", decision="records/D61.md", program="drop_components.py",
                parents=PARENTS, outputs=OUTPUTS, reserve_bytes=1_000_000_000,
                code=[*base["code"], "drop_reference.py", "pair_removal.py",
                      "test_drop_components.py", "DROP_COMPONENTS.md"])


def pooled(raw, ratios):
    """Broadcast over any leading dimensions. The final two input axes are channel and cell."""
    assert raw.shape[-2:] == (4, 576) and ratios.shape[-1] == 4
    assert np.all(ratios[..., 0] == 1.) and ratios.min() > 0 and ratios.dtype == np.float64
    field = (raw * ratios[..., None]).sum(axis=-2)
    top = np.partition(field, -2, axis=-1)[..., -2:]
    return 5*top[..., 1] + 11*top[..., 0] + field.mean(-1)


def medmad(x):
    center = np.median(x, axis=-1)
    return center, np.median(np.abs(x-center[..., None]), axis=-1)


def train(normal, removed, anchor, stack):
    """All n original queries in every support fit. Removed maps indexed by donor then query."""
    n = len(normal)
    assert normal.shape == (n, 4, 576) and removed.shape == (n, n, 4, 576)
    assert normal.dtype == removed.dtype == np.float32 and np.isfinite(removed).all()
    assert np.all(removed >= normal) and np.all(removed[:, :, 0] == normal[:, 0])
    assert np.array_equal(removed[np.arange(n), np.arange(n)], normal)
    # The old implementation clamps MADs from below. A stored scale strictly
    # greater than the floor certifies that the raw MAD was never clamped.
    params = {}
    for name in ("layers", "PKB0131"):
        params[name] = [np.stack([np.broadcast_to(before, after.shape), after])
                        for before, after in zip(anchor[name], stack[name], strict=True)]
    loc, scale = (x[..., 0] for x in params["layers"])
    assert scale.shape == (2, n, 4) and np.all(scale[:, :, 0] == scale[0, 0, 0])
    assert np.isfinite(scale).all() and scale.min() > FLOOR, "layer MAD touches the floor"
    weights = scale[..., :1]/scale
    unit = 64*float(scale[0, 0, 0])
    raw_center, raw_mad = params["PKB0131"]
    assert raw_mad.min() > FLOOR, "PKB MAD touches the floor"
    centers, spreads = np.empty((2, 2, n)), np.empty((2, 2, n))
    max_gap = 0.
    for w in range(2):
        for j, raw in enumerate((normal[None], removed)):
            signal = pooled(raw, weights[w, :, None, :])
            assert signal.shape == (n, n) and np.isfinite(signal).all()
            centers[w, j], spreads[w, j] = medmad(signal)
            if w == j:
                bias = 17*(weights[w]*loc[w]).sum(-1)
                for actual, expected in ((centers[w, j], unit*raw_center[w]+bias),
                                         (spreads[w, j], unit*raw_mad[w])):
                    assert np.allclose(actual, expected, rtol=1e-12, atol=1e-12)
                    max_gap = max(max_gap, float(np.abs(actual-expected).max()))
        assert np.all(centers[w, 1] + 1e-12 >= centers[w, 0])
    assert spreads.min()/unit > FLOOR, "crossed PKB MAD touches the floor"
    # At fixed W, center uses N1 location with N0 spread. mad does the converse.
    med = centers[:, [0, 1, 1, 0]]
    mad = spreads[:, [0, 1, 0, 1]]
    tau = med + K*mad
    assert np.allclose(tau[:, 1]-tau[:, 0], tau[:, 2]+tau[:, 3]-2*tau[:, 0],
                       rtol=1e-12, atol=1e-12)
    assert np.all(tau[0, 0] == tau[0, 0, 0])
    return dict(weights=weights, med=med, mad=mad, tau=tau, scale=scale, unit=unit,
                audit=dict(min_layer_mad=float(scale.min()), min_raw_pkb_mad=float(raw_mad.min()),
                           min_crossed_pkb_mad=float(spreads.min()/unit), max_fit_gap=max_gap))


def decide(full, removed, model, old):
    """Sixteen flags per donor. QWN diagonals must give the original four D54 decisions."""
    n = len(removed)
    assert full.shape == (4, 576) and removed.shape == (n, 4, 576) and old.shape == (4, n)
    assert np.all(removed >= full) and np.all(removed[:, 0] == full[0])
    weights, med, mad, tau = (model[k] for k in ("weights", "med", "mad", "tau"))
    f = np.stack([pooled(x, weights) for x in (full, removed)])
    assert f.shape == (2, 2, n) and np.all(f[1] >= f[0])
    margins = f[:, :, None, :] - tau
    flags = (margins >= 0).reshape(len(CASES), n)
    assert not np.any(flags[:8] & ~flags[8:])
    original = ((f[:, :, None, :] - med)/mad/dr.gate.old.MAD_TO_SD).reshape(len(CASES), n)[D54]
    assert np.allclose(original, old, rtol=1e-10, atol=1e-10)
    assert np.array_equal(flags[D54], old >= dr.CUT), "D54 gate mismatch, including threshold ties"
    return flags, float(np.abs(original-old).max()), float(np.min(np.abs(margins)/mad[0, 0]))


def components(key, ids, model):
    dataset, prod = key.split("/", 1)
    weights, med, mad, tau = (model[k] for k in ("weights", "med", "mad", "tau"))
    for j, sid in enumerate(ids):
        reference = float(mad[0, 0, j])
        for w, idx in cartesian(range(2), range(4)):
            values = dict(dataset=dataset, product=prod, donor=j, id=sid, W=w, N=NAMES[idx],
                          s0=model["unit"]/64, center=med[w, idx, j], mad=mad[w, idx, j],
                          threshold=tau[w, idx, j], original_mad=reference)
            for i, t in enumerate(dr.maps.TAPS, 1):
                values[f"w{t}"] = weights[w, j, i]
                values[f"original_w{t}"] = weights[0, j, i]
            for base, prefix in ((0, "parent"), (w, "same_w")):
                for a, x in (("center", med), ("mad", mad), ("threshold", tau)):
                    delta = x[w, idx, j]-x[base, 0, j]
                    values[f"{prefix}_{a}_delta"] = delta
                    values[f"{prefix}_{a}_in_mad"] = delta/reference
            yield values



def prepare(models, checks):
    fitted = {}
    stamps = get(path_for("D09", "out/summary.json"))["products"]
    for key, (_, (anchors, _, stack), _) in models.items():
        check_stop()
        proof = checks[key]
        n = proof["n"]
        path = R / "bank" / key / "normal.npy"
        assert sha(path) == proof["normal"] == stamps[key]["normal"]
        normal = np.load(path, allow_pickle=False)
        taps = []
        for layer in dr.maps.TAPS:
            path = path_for("D09", f"out/{key}/tap{layer}.npy")
            assert sha(path) == stamps[key]["taps"][str(layer)]["sha"]
            taps.append(np.load(path, allow_pickle=False))
        raw = np.empty((n, n, 4, 576), np.float32)
        for i, full in enumerate(normal):
            d = np.stack([x[i] for x in taps], axis=1).reshape(n, 3, 576, 4)
            raw[:, i], _ = dr.remove(full, d, dr.peaks_of(full, anchors["p"]), omit=i)
        assert [dr.gate.sha_array(x) for x in raw] == proof["removed"]
        fitted[key] = train(normal, raw, anchors["p"], stack)
    return fitted


def query(sim, model, old):
    full = dr.maps.expand(sim)
    d = (np.float32(1)-np.clip(sim[:, 576:], -1., 1.)).reshape(len(sim), 3, 576, 4)
    raw, _ = dr.remove(full, d, (0, 1))
    return decide(full, raw, model, old)


def events(samples, flags, actions, old):
    masks, y = dr.masks(samples)
    masks["combined"] = np.ones(len(samples), bool)
    assert flags.shape[0] == len(CASES) and flags.shape[-1] == len(samples)
    assert flags.dtype == np.bool_ and np.array_equal(flags[D54], old >= dr.CUT)
    assert actions.shape == (2, len(samples)) and np.isfinite(actions).all()
    scores = np.where(flags, actions[1], actions[0])
    threshold = dr.thresholds(scores[..., masks["calibration"]])
    baseline = float(threshold[0, 0])
    assert np.all(threshold[0] == baseline)
    result = dict(gate=flags, fixed=scores > baseline, alarm=scores > threshold[..., None])
    # Recompute the historical corners from the original D54 scores in a separate path.
    previous = np.where(old >= dr.CUT, actions[1], actions[0])
    control = np.sort(previous[..., masks["calibration"]], axis=-1)
    cut = control[..., control.shape[-1]-control.shape[-1]//20-1]
    assert np.array_equal(scores[D54], previous) and np.array_equal(threshold[D54], cut)
    assert np.array_equal(result["alarm"][D54], previous > cut[..., None])
    assert np.array_equal(result["fixed"][D54], previous > cut[0, 0])
    return result, masks, y, scores, threshold


def classify_changes(before, left, right, joint):
    """Eight exhaustive same-query patterns, with changes relative to the same local baseline."""
    a, b, c = left != before, right != before, joint != before
    return dict(stable=~a & ~b & ~c, left_only=a & ~b & c, right_only=~a & b & c,
                either=a & b & c, joint_only=~a & ~b & c, cancel_left=a & ~b & ~c,
                cancel_right=~a & b & ~c, cancel_both=a & b & ~c)


def designs():
    def at(q, w, which):
        return CASES.index((q, w, which))
    for q in range(2):
        yield "WN", q, None, [at(q, 0, "0"), at(q, 1, "0"), at(q, 0, "1"), at(q, 1, "1")]
        for w in range(2):
            yield "center_mad", q, w, [at(q, w, t) for t in ("0", "center", "mad", "1")]


def analyze(key, ids, samples, flags, actions, old, different):
    observed, masks, y, scores, th = events(samples, flags, actions, old)
    dataset, prod = key.split("/", 1)
    base = observed["alarm"][0, 0]
    gate = observed["gate"] != observed["gate"][0, 0]
    altered = scores != scores[0, 0]
    assert not (altered & ~gate).any()
    effects, interactions = [], []
    for name, mask in masks.items():
        def count(x):
            return x[..., mask].sum(-1)
        size = int(mask.sum())
        common = dict(dataset=dataset, product=prod, size=name, images=size,
                      groups=len({s["group_id"] for s, yes in zip(samples, mask) if yes}))
        fixed = observed["fixed"] != base
        alarm = observed["alarm"] != base
        high = observed["gate"]
        data = dict(changed=count(gate), high=count(high), up=count(gate & high), down=count(gate & ~high),
                    set_changed=count(gate & different), score_changed=count(altered),
                    ties=count(scores == th[..., None]), parent_ties=count(scores == th[0, 0]),
                    threshold_only=count(alarm & ~fixed), threshold_reversed=count(fixed & ~alarm),
                    unchanged_gate_flips=count(alarm & ~gate), unchanged_score_flips=count(alarm & ~altered))
        for event, prefix in (("alarm", ""), ("fixed", "fixed_")):
            end = observed[event]
            flipped = end != base
            data[prefix+"alarms"] = count(end)
            data[prefix+"net"] = count(end) - int(base[mask].sum())
            data[prefix+"flips"] = count(flipped)
            data[prefix+"rescued"] = count(flipped & (end == y))
            data[prefix+"lost"] = count(flipped & (end != y))
            assert np.array_equal(data[prefix+"flips"], data[prefix+"rescued"]+data[prefix+"lost"])
        assert np.array_equal(data["flips"], data["fixed_flips"]+data["threshold_only"]-data["threshold_reversed"])
        assert (data["unchanged_gate_flips"] <= data["unchanged_score_flips"]).all()
        for i, (q, w, which) in enumerate(CASES):
            for j, sid in enumerate(ids):
                effects.append(dict(**common, mode=MODES[i], Q=q, W=w, N=which, donor=j, id=sid,
                                    threshold=float(th[i, j]) if size else None,
                                    parent_threshold=float(th[0, 0]) if size else None,
                                    **{k: int(x[i, j]) if size else None for k, x in data.items()}))
        for kind, q, w, design in designs():
            for event, values in observed.items():
                original, left, right, joint = values[design]
                categories = classify_changes(original, left, right, joint)
                counts = {k: count(x) for k, x in categories.items()}
                assert np.all(sum(counts.values()) == size)
                changed = joint != original
                assert np.array_equal(count(changed), counts["left_only"]+counts["right_only"]+
                                      counts["either"]+counts["joint_only"])
                counts.update(changed=count(changed), up=count(changed & joint), down=count(changed & ~joint),
                              left_changed=count(left != original), right_changed=count(right != original))
                for j, sid in enumerate(ids):
                    interactions.append(dict(**common, design=kind, Q=q, W=w, event=event, donor=j, id=sid,
                                             **{k: int(x[j]) if size else None for k, x in counts.items()}))
    return effects, interactions


def summarize(rows, kind):
    """Group product and dataset summaries. Counts sum donor-image pairs, not new independent images."""
    dims = {"effects": ("size", "mode", "Q", "W", "N"),
            "interactions": ("size", "design", "Q", "W", "event"),
            "components": ("W", "N")}[kind]
    groups = defaultdict(list)
    for r in rows:
        for prod in (r["product"], "ALL"):
            groups[(r["dataset"], prod, *(r[k] for k in dims))].append(r)
    for (dataset, prod, *args), source in groups.items():
        summary = dict(dataset=dataset, product=prod, kind=kind, donors=len(source),
                       **dict(zip(dims, args, strict=True)))
        if kind == "components":
            for k in ("parent_threshold_in_mad", "same_w_center_in_mad", "same_w_mad_in_mad",
                      "same_w_threshold_in_mad"):
                x = np.array([v[k] for v in source])
                summary[k+"_up"] = int((x > 0).sum())
                summary[k+"_down"] = int((x < 0).sum())
                for p, value in zip((5, 50, 95), np.percentile(x, [5, 50, 95]), strict=True):
                    summary[f"{k}_p{p}"] = float(value)
        else:
            valid = [v for v in source if v["images"]]
            summary.update(images=sum(v["images"] for v in source if v["donor"] == 0),
                           donor_images=sum(v["images"] for v in valid), eligible=len(valid))
            for k in source[0]:
                if k in summary or k in ("donor", "id", "groups", "threshold", "parent_threshold"):
                    continue
                summary[k] = sum(v[k] for v in valid) if valid else None
            for k in (("changed", "flips", "fixed_flips") if kind == "effects" else ("changed", "joint_only")):
                summary["zero_"+k] = sum(v[k] == 0 for v in valid) if valid else None
        yield summary


def registry(state):
    cfg = config()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert all(state["config"][k] == v for k, v in cfg.items() if k not in ("code", "reserve_bytes"))
    assert set(cfg["code"]) <= set(state["config"]["code"])
    runs = {t: info(t) for t in PARENTS}
    assert [r[0].name for r in runs.values()] == state["parents"]
    assert {tag: r[2]["receipt"] for tag, r in runs.items()} == state["receipts"]
    old = runs["D54"][1]
    assert old["config"]["program"] == "drop_reference.py" and old["config"]["parents"] == dr.PARENTS
    assert old["config"]["pred"] == cfg["pred"] and old["parents"] == state["parents"][:-1]
    assert old["receipts"] == {k: state["receipts"][k] for k in dr.PARENTS}
    assert old["samples"] == state["samples"] == {r: sha(manifest(r)) for r in cfg["samples"]}
    assert runs["D09"][1]["samples"] == {"support": state["samples"]["support"]}
    assert runs["Q09"][1]["samples"] == state["samples"]
    for name in ("drop_reference.py", "binary_inputs.py", "paired.py", "reference_gate.py", "tables.py"):
        assert old["code"][name] == state["code"][name]
    previous = get(path_for("D54", "out/summary.json"))
    assert previous["modes"] == list(dr.MODES) and previous["parent"] == dr.q.PARENT
    assert previous["high_cut"] == dr.CUT and previous["epsilon"] == dr.EPS
    expected = {}
    with path_for("D54", "out/effects.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["dataset"], row["product"], int(row["donor"]), row["size"], row["mode"])
            assert key not in expected
            expected[key] = row
    assert len(expected) == 844*4*6
    return runs, previous, expected


def check_effects(rows, prior):
    modes = {MODES[i]: old for i, old in zip(D54, dr.MODES, strict=True)}
    cache = {(x["mode"], x["donor"], x["size"]): x for x in prior}
    for r in rows:
        if r["mode"] in modes and r["size"] != "combined":
            old = cache.pop((modes[r["mode"]], r["donor"], r["size"]))
            assert all(r[k] == old[k] for k in set(r).intersection(old) - {"mode"})
    assert not cache


def main(path):
    state = get(path)
    runs, previous, expected = registry(state)
    records, flags, seen = defaultdict(list), defaultdict(list), Counter()
    gap, margin = 0., np.inf
    with dr.maps.Evidence("Q09") as evidence:
        models, checks = dr.prepare(evidence.index, runs["D09"][1])
        assert checks == previous["products"]
        fitted = prepare(models, checks)
        for i, (item, group, gates) in enumerate(dr.bi.sources(state), 1):
            if i % 250 == 0:
                print(i, flush=True)
                check_stop()
            key = product(item)
            role = item["role"]
            sim = evidence.read(item, full=True)["maxima"]
            prior = dr.query(item, group, gates, evidence.index[item["id"]], sim, models[key][1],
                             not seen[key, role])
            data, err, distance = query(sim, fitted[key], prior[1])
            gap, margin = max(gap, err), min(margin, distance)
            records[key].append(prior)
            flags[key].append(data)
            seen[key, role] += 1
    assert set(records) == set(models) and sum(seen.values()) == 12221 and len(seen) == 54
    folder = path.parent/"out"
    folder.mkdir()
    tables = dict(components=[], effects=[], interactions=[])
    parents = []
    for key, (ids, _, support) in models.items():
        check_stop()
        assert seen[key, "A"] and seen[key, "calibration"]
        data = records.pop(key)
        _, old = dr.summarize(key, ids, data, support)
        witness.verify_single(old, expected)
        parents.extend(r for r in old if r["mode"] == "parent" and r["donor"] == 0)
        samples, values, scores, diff, _ = zip(*data, strict=True)
        effects, interactions = analyze(key, ids, samples, np.stack(flags.pop(key), axis=-1),
                                        np.asarray(scores, float).T, np.stack(values, axis=-1), np.array(diff))
        check_effects(effects, old)
        tables["effects"].extend(effects)
        tables["interactions"].extend(interactions)
        tables["components"].extend(components(key, ids, fitted[key]))
    assert not flags and not expected and dr.baseline(parents) == previous["baseline"]
    assert [len(v) for v in tables.values()] == [844*8, 844*7*16, 844*7*6*3]
    summaries = []
    for name, rows in tables.items():
        summaries.extend(summarize(rows, name))
        with (folder/(name+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    output(folder, "summary", summaries)
    dr.paired.write(folder/"summary.json", dict(parent=dr.q.PARENT, baseline=previous["baseline"],
                    modes=MODES, witnesses=dict(zip(dr.MODES, (MODES[i] for i in D54), strict=True)),
                    references=844, images=12221, mad_floor=FLOOR, high_cut=dr.CUT, coefficient=K,
                    max_risk_gap=gap, min_abs_margin_original_mad=margin,
                    products={key: source["audit"] for key, source in fitted.items()},
                    single_checks=844*4*6, new_forwards=0))
    dr.paired.write(folder/"audit.json", dict(inputs=state["receipts"], samples=state["samples"],
                    outputs={p.name: sha(p) for p in folder.iterdir()}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

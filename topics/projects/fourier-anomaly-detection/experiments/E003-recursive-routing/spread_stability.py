"""D65. Matched donor deletions under two support-spread estimators."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import os
from pathlib import Path
import sys

import numpy as np

import affine_gate as ag
import drop_reference as dr
import pair_removal as witness
from control import R, digest, get, sha
from runio import product
from study import check_stop, info, manifest, path_for
from switches import blocks
from tables import output


BACKGROUNDS = ("rpb", "uen")
SCALES = ("mad", "pair")
PARENTS = [*dr.PARENTS, "D54", "G17", "G60"]
OUTPUTS = ["cuts.csv", "effects.csv", "overlap.csv", "products.csv", "summary.json", "audit.json"]


def spread(values, pair):
    """FP64 last-axis scale. Each unordered pair occurs once, including tied values."""
    if (not isinstance(values, np.ndarray) or values.dtype != np.float64 or values.ndim == 0
            or values.shape[-1] < 2 or not np.isfinite(values).all() or type(pair) is not bool):
        raise ValueError("finite float64 array with >=2 support values per row and bool pair required")
    if pair:
        left, right = np.triu_indices(values.shape[-1], 1)
        result = np.median(np.abs(values[..., left]-values[..., right]), axis=-1)/np.sqrt(2.)
    else:
        result = np.median(np.abs(values-np.median(values, axis=-1, keepdims=True)), axis=-1)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite support spread")
    return result


def cut(values, pair):
    """Same arithmetic as affine_gate.fit for pair=False. No terminal MAD floor."""
    scale = spread(values, pair)
    result = np.median(values, axis=-1) + ag.OLD.RISK_THRESHOLD * ag.OLD.MAD_TO_SD * scale
    if not np.isfinite(result).all():
        raise ValueError("nonfinite support cutoff")
    return result


def config():
    base = dr.config()
    return dict(base, name="D65a", decision="records/D65a.md", program="spread_stability.py",
                retry_of="20261226T142325Z-gpu41-37f13f9397684ce8abd8f27818151adc",
                parents=PARENTS, outputs=OUTPUTS, reserve_bytes=1_000_000_000,
                code=[*base["code"], "drop_reference.py", "pair_removal.py", "affine_gate.py",
                      "simple_gate.py", "test_spread_stability.py", "SPREAD_STABILITY.md", "records/D65.md"])


def train(normal, removed):
    """Entry 0 is the full parent. Entry j+1 removes donor j from all three taps."""
    n = len(normal)
    assert removed.shape == (n, n, 4, 576) and np.all(removed >= normal)
    assert np.array_equal(removed[np.arange(n), np.arange(n)], normal)
    assert np.all(removed[:, :, 0] == normal[:, 0])
    scores = np.empty((2, n+1, n))
    ratios = np.empty((n+1, 3))
    for i, x in enumerate((normal, *removed)):
        report = ag.fit(x)
        ratios[i] = report["ratio"]
        pools = ag.pools(x, ratios[i])
        for b, bg in enumerate(BACKGROUNDS):
            scores[b, i] = pools["r60_"+bg]
            assert cut(scores[b, i], False) == report["arms"]["r60_"+bg]["cut"]
    values = np.stack([spread(scores, p) for p in (False, True)], axis=1)
    cuts = np.stack([cut(scores, p) for p in (False, True)], axis=1)
    assert np.all(values[:, 0, 0] > 0), "parent MAD required to normalize shifts"
    return dict(ratios=ratios, median=np.median(scores, axis=-1), spread=values, cuts=cuts,
                support_high=(scores[:, None] >= cuts[..., None]).sum(-1))


def cut_rows(key, ids, model):
    dataset, prod = key.split("/", 1)
    for b, bg in enumerate(BACKGROUNDS):
        common = float(model["spread"][b, 0, 0])
        center = model["median"][b]
        for s, scale in enumerate(SCALES):
            tau = model["cuts"][b, s]
            sigma = model["spread"][b, s]
            high = model["support_high"][b, s]
            for i, sid in enumerate(ids, 1):
                delta = float(tau[i]-tau[0])
                yield dict(dataset=dataset, product=prod, bg=bg, scale=scale, donor=i-1, id=sid,
                           n=len(ids), common_mad=common, parent_center=center[0], center=center[i],
                           parent_spread=sigma[0], spread=sigma[i], parent_cut=tau[0], cut=tau[i],
                           shift=delta, abs_shift=abs(delta), abs_shift_in_mad=abs(delta)/common,
                           parent_support_high=high[0], support_high=high[i])


def pools(raw, ratios):
    """G60 operand order, broadcasting one raw field or one per supplied set of ratios."""
    assert raw.ndim == 3 and raw.shape[1:] == (4, 576) and raw.dtype == np.float32
    assert ratios.ndim == 2 and ratios.shape[1] == 3 and ratios.dtype == np.float64
    assert len(raw) in (1, len(ratios)) and np.isfinite(ratios).all() and ratios.min() > 0
    d = raw.astype(float)
    weighted = np.broadcast_to(d[:, 0], (len(ratios), 576)).copy()
    unit = d[:, 0].copy()
    for j in range(3):
        weighted += ratios[:, j, None]*d[:, j+1]
        unit += d[:, j+1]
    a, b = (np.partition(field, -2, axis=1)[:, -2:] for field in (weighted, unit))
    rpb = 5.*a[:, 1] + 11.*a[:, 0] + weighted.mean(axis=1)
    uen = 8.*b[:, 1] + 8.*b[:, 0]
    return np.stack([rpb, np.broadcast_to(uen, rpb.shape)])


def decide(full, removed, model, old, audit=False):
    """Shape [background, scale, parent then Q0 donors then Q1 donors]."""
    ratios, cuts = model["ratios"], model["cuts"]
    n = len(removed)
    assert cuts.shape == (2, 2, n+1) and old.shape == (4, n)
    q0 = pools(full[None], ratios)
    q1 = pools(removed, ratios[1:])
    assert np.all(q1 >= q0[:, 1:]) and np.all(q0[1] == q0[1, 0])
    values = np.concatenate((q0, q1), axis=1)
    limit = np.concatenate((cuts, cuts[:, :, 1:]), axis=2)
    flags = values[:, None] >= limit
    assert not (flags[:, :, 1:n+1] & ~flags[:, :, n+1:]).any()
    assert np.all((old[0] >= dr.CUT) == flags[0, 0, 0])
    assert np.array_equal(old[2] >= dr.CUT, flags[0, 0, 1:n+1])
    assert np.array_equal(old[3] >= dr.CUT, flags[0, 0, n+1:])
    if audit:
        for i in range(n):
            for x, j in ((full, i+1), (removed[i], n+1+i)):
                check = ag.pools(x[None], ratios[i+1])
                for b, bg in enumerate(BACKGROUNDS):
                    assert check["r60_"+bg][0] == values[b, j]
    return flags, values[:, 0]


def verify_parent(values, flags, model, group, controls, maps_sha):
    for b, bg in enumerate(BACKGROUNDS):
        a = "r60_"+bg
        high = bool(flags[b, 0, 0])
        action = dr.bi.HIGH if high else dr.bi.LOW
        signals = dict(pool=float(values[b]), cut=float(model["cuts"][b, 0, 0]))
        parent = dr.bi.copy_action(group[action], a, high, action, signals)
        parent["maps_sha"] = maps_sha
        assert controls[a] == parent


def prepare(models, checks, archive):
    stamps = get(path_for("D09", "out/summary.json"))["products"]
    result = {}
    assert set(models) == set(checks) == set(archive)
    for key, (ids, _, _) in models.items():
        check_stop()
        n = len(ids)
        parent = archive[key]
        assert parent["ids"] == digest(ids) and parent["n"] == n
        path = R / "bank" / key / "normal.npy"
        assert sha(path) == checks[key]["normal"] == stamps[key]["normal"] == parent["source"]
        normal = np.load(path, allow_pickle=False)
        taps = []
        for layer in dr.maps.TAPS:
            path = path_for("D09", f"out/{key}/tap{layer}.npy")
            assert sha(path) == stamps[key]["taps"][str(layer)]["sha"]
            taps.append(np.load(path, allow_pickle=False))
        removed = np.empty((n, n, 4, 576), np.float32)
        for i, full in enumerate(normal):
            d = np.stack([x[i] for x in taps], axis=1).reshape(n, 3, 576, 4)
            removed[:, i], _ = dr.remove(full, d, (0, 1), omit=i)
        assert [dr.gate.sha_array(x) for x in removed] == checks[key]["removed"]
        model = train(normal, removed)
        assert model["ratios"][0].tolist() == parent["ratio"]
        for b, bg in enumerate(BACKGROUNDS):
            arm = parent["arms"]["r60_"+bg]
            assert model["cuts"][b, 0, 0] == arm["cut"]
            assert model["median"][b, 0] == arm["median"]
            assert model["spread"][b, 0, 0] == arm["mad"]
            assert model["support_high"][b, 0, 0] == arm["support_high"]
        result[key] = model
    return result


def overlap(parent, changed, mask):
    """Matched MAD and pair comparisons relative to their own unmodified decisions."""
    assert parent.shape[0:2] == changed.shape[0:2] == (2, 2)
    assert parent.shape[2:] == (1, len(mask)) and changed.shape[-1] == len(mask)
    a, b = parent[:, 0], parent[:, 1]
    flags = changed != parent
    left, right = flags[:, 0], flags[:, 1]
    def count(x):
        return x[..., mask].sum(-1)
    data = dict(mad_parent=count(a), pair_parent=count(b), parent_both=count(a & b),
                parent_disagree=count(a != b), mad_changed=count(left), pair_changed=count(right),
                mad_only=count(left & ~right), pair_only=count(right & ~left),
                both=count(left & right), neither=count(~left & ~right),
                same_parent_mad_only=count((a == b) & left & ~right),
                same_parent_pair_only=count((a == b) & right & ~left),
                same_parent_both=count((a == b) & left & right))
    assert np.array_equal(data["mad_changed"], data["mad_only"]+data["both"])
    assert np.array_equal(data["pair_changed"], data["pair_only"]+data["both"])
    assert np.all(data["mad_only"]+data["pair_only"]+data["both"]+data["neither"] == mask.sum())
    assert np.array_equal(data["mad_parent"]+data["pair_parent"],
                          data["parent_disagree"]+2*data["parent_both"])
    return data


def analyze(key, ids, samples, flags, actions, different):
    masks, y = dr.masks(samples)
    masks["combined"] = np.ones(len(samples), bool)
    n = len(ids)
    assert flags.shape == (2, 2, 1+2*n, len(samples)) and flags.dtype == np.bool_
    assert actions.shape == (2, len(samples)) and np.isfinite(actions).all()
    scores = np.where(flags, actions[1], actions[0])
    thresholds = dr.thresholds(scores[..., masks["calibration"]])
    fixed = scores > thresholds[:, :, :1, None]
    alarm = scores > thresholds[..., None]
    base = alarm[:, :, :1]
    assert np.array_equal(base, fixed[:, :, :1])
    changed = flags != flags[:, :, :1]
    moved = scores != scores[:, :, :1]
    assert not (moved & ~changed).any()
    flips = alarm != base
    fixed_flips = fixed != base
    dataset, prod = key.split("/", 1)
    effects, overlaps = [], []
    for size, mask in masks.items():
        def count(value):
            return value[..., mask].sum(-1)
        images = int(mask.sum())
        common = dict(dataset=dataset, product=prod, size=size, images=images,
                      groups=len({s["group_id"] for s, ok in zip(samples, mask) if ok}))
        stats = dict(high=count(flags), changed=count(changed), up=count(changed & flags),
                     down=count(changed & ~flags), score_changed=count(moved), set_changed=count(changed & different),
                     threshold_only=count(flips & ~fixed_flips), threshold_reversed=count(fixed_flips & ~flips),
                     unchanged_gate_flips=count(flips & ~changed), unchanged_score_flips=count(flips & ~moved),
                     ties=count(scores == thresholds[..., None]), parent_ties=count(scores == thresholds[:, :, :1, None]),
                     threshold=thresholds)
        for prefix, event in (("", alarm), ("fixed_", fixed)):
            switch = event != base
            stats[prefix+"alarms"] = count(event)
            stats[prefix+"net"] = count(event)-count(base)
            stats[prefix+"flips"] = count(switch)
            stats[prefix+"rescued"] = count(switch & (event == y))
            stats[prefix+"lost"] = count(switch & (event != y))
            assert np.array_equal(stats[prefix+"flips"], stats[prefix+"rescued"]+stats[prefix+"lost"])
        assert np.array_equal(stats["changed"], stats["up"]+stats["down"])
        assert np.array_equal(stats["flips"], stats["fixed_flips"]+stats["threshold_only"]-stats["threshold_reversed"])
        counts = {name: overlap(event[:, :, :1], event[:, :, 1:], mask)
                  for name, event in (("gate", flags), ("fixed", fixed), ("alarm", alarm))}
        for b, bg in enumerate(BACKGROUNDS):
            for pos in range(2*n):
                q, j = divmod(pos, n)
                base_row = dict(**common, bg=bg, condition=("Q0WN", "Q1WN")[q], donor=j, id=ids[j])
                for s, name in enumerate(SCALES):
                    parent = {"parent_"+k: stats[k][b, s, 0].item() if images else None
                              for k in ("high", "alarms", "threshold")}
                    values = {k: v[b, s, pos+1].item() if images else None for k, v in stats.items()}
                    effects.append(dict(**base_row, scale=name, **parent, **values))
                for event, values in counts.items():
                    row = {k: v[b, pos if v.shape[1] != 1 else 0].item() if images else None
                           for k, v in values.items()}
                    overlaps.append(dict(**base_row, event=event, **row))
    return effects, overlaps


def products(rows, kind):
    dims = {"cuts": ["bg", "scale"], "effects": ["bg", "scale", "size", "condition"],
            "overlap": ["bg", "size", "condition", "event"]}[kind]
    dims = ["dataset", "product", *dims]
    buckets = dr.paired.bucket(rows, lambda x: tuple(x[k] for k in dims))
    for keys, records in buckets.items():
        n = len(records)
        assert sorted(r["donor"] for r in records) == list(range(n)) and n in (12, 32)
        result = dict(zip(dims, keys, strict=True), kind=kind, donors=n)
        first = records[0]
        if kind == "cuts":
            for k in ("parent_center", "parent_spread", "parent_cut", "common_mad", "parent_support_high"):
                assert all(r[k] == first[k] for r in records)
                result[k] = first[k]
            shifts = np.array([r["abs_shift_in_mad"] for r in records])
            result.update(mean_abs_in_mad=float(shifts.mean()), median_abs_in_mad=float(np.median(shifts)),
                          max_abs_in_mad=float(shifts.max()), cut_up=sum(int(r["shift"] > 0) for r in records),
                          cut_down=sum(int(r["shift"] < 0) for r in records))
        else:
            fixed = (("parent_high", "parent_alarms", "parent_threshold") if kind == "effects"
                     else ("mad_parent", "pair_parent", "parent_both", "parent_disagree"))
            result.update(images=first["images"], groups=first["groups"], donor_images=n*first["images"])
            for k in fixed:
                assert all(r[k] == first[k] for r in records)
                result[k] = first[k]
            for k in first:
                if k not in result and k not in ("id", "donor", "threshold"):
                    result[k] = sum(r[k] for r in records) if first["images"] else None
            if kind == "effects":
                for k in ("changed", "fixed_flips", "flips"):
                    result["zero_"+k] = sum(r[k] == 0 for r in records) if first["images"] else None
        yield result


def check_effects(effects, previous):
    index = {(r["donor"], r["size"], r["mode"]): r for r in previous if r["mode"] in ("fit", "both")}
    for r in effects:
        if r["bg"] == "rpb" and r["scale"] == "mad" and r["size"] != "combined":
            mode = "fit" if r["condition"] == "Q0WN" else "both"
            ref = index.pop((r["donor"], r["size"], mode))
            assert all(ref[k] == r[k] for k in set(ref).intersection(r))
    assert not index


def registry(state):
    cfg = config()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert all(state["config"][k] == v for k, v in cfg.items() if k not in ("code", "reserve_bytes"))
    assert set(cfg["code"]) <= set(state["config"]["code"])
    runs = {k: info(k) for k in PARENTS}
    assert [r[0].name for r in runs.values()] == state["parents"]
    assert {k: r[2]["receipt"] for k, r in runs.items()} == state["receipts"]
    assert state["samples"] == {k: sha(manifest(k)) for k in cfg["samples"]}
    assert runs["D09"][1]["samples"] == {"support": state["samples"]["support"]}
    assert runs["Q09"][1]["samples"] == state["samples"]
    for tag, parents, files in (
        ("D54", dr.PARENTS, ["drop_reference.py", "paired.py", "reference_gate.py", "tables.py"]),
        ("G60", ag.PARENTS, ["affine_gate.py", "simple_gate.py", "binary_inputs.py"])):
        old = runs[tag][1]
        assert old["samples"] == state["samples"] and old["config"]["program"] == files[0]
        assert old["config"]["parents"] == parents and old["config"]["pred"] == cfg["pred"]
        assert old["receipts"] == {t: state["receipts"][t] for t in parents}
        assert old["parents"] == [runs[t][0].name for t in parents]
        assert all(old["code"][k] == state["code"][k] for k in files)
    assert runs["G60"][1]["config"]["arms"] == ag.ARMS
    previous = get(path_for("D54", "out/summary.json"))
    assert previous["modes"] == list(dr.MODES) and previous["parent"] == dr.q.PARENT
    expected = {}
    with path_for("D54", "out/effects.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["dataset"], row["product"], int(row["donor"]), row["size"], row["mode"])
            assert key not in expected
            expected[key] = row
    assert len(expected) == 844*4*6
    return runs, previous, expected


def query(item, group, gates, row, sim, d54, model, controls, audit):
    # Share D54's removal field across both backgrounds and scales.
    anchors, fits, stack = d54
    assert row["key"] == product(item) and row["visual"] == group[dr.bi.LOW]["visual_hash"]
    assert row["signature"] == digest({k: group[dr.bi.LOW][k] for k in dr.gate.SIGNATURE})
    assert row["n"] == len(sim) == len(fits) and row["support_index"] is None
    full = dr.maps.expand(sim)
    original = dr.ref.check_anchors(full, anchors, gates)
    assert dr.gate.sha_array(full) == row["maps"]
    parent = dr.ref.emit(dr.q.PARENT, full, anchors["p"], group)
    assert all(gates["p"][k] == v for k, v in parent.items())
    d = (np.float32(1)-np.clip(sim[:, 576:], -1., 1.)).reshape(len(sim), 3, 576, 4)
    dropped, use = dr.remove(full, d, dr.peaks_of(full, anchors["p"]), audit=audit)
    old, rises = dr.crossed(full, dropped, anchors["p"], fits, stack, audit)
    assert np.all(old[0] == original)
    flags, values = decide(full, dropped, model, old, audit)
    verify_parent(values, flags, model, group, controls, row["maps"])
    low, high = group[dr.bi.LOW], group[dr.bi.HIGH]
    assert (high if original >= dr.CUT else low)["score"] == parent["score"]
    record = item, old, (low["score"], high["score"]), low["selected"] != high["selected"], {**use, **rises}
    return record, flags


def main(path):
    state = get(path)
    runs, previous, expected = registry(state)
    records, flags, seen = defaultdict(list), defaultdict(list), Counter()
    with dr.maps.Evidence("Q09") as evidence:
        models, checks = dr.prepare(evidence.index, runs["D09"][1])
        assert checks == previous["products"]
        fitted = prepare(models, checks, get(path_for("G60", "out/fits.json")))
        stream = zip(dr.bi.sources(state), blocks(runs["G60"][3], ag.ARMS), strict=True)
        for i, ((item, group, gates), (sid, controls)) in enumerate(stream, 1):
            if i % 250 == 0:
                print(i, flush=True)
                check_stop()
            assert sid == item["id"]
            key = product(item)
            role = item["role"]
            sim = evidence.read(item, full=True)["maxima"]
            old, data = query(item, group, gates, evidence.index[sid], sim, models[key][1],
                              fitted[key], controls, not seen[key, role])
            records[key].append(old)
            flags[key].append(data)
            seen[key, role] += 1
    assert set(records) == set(models) and sum(seen.values()) == 12221 and len(seen) == 54
    folder = path.parent/"out"
    folder.mkdir()
    tables = dict(cuts=[], effects=[], overlap=[])
    parents = []
    for key, (ids, _, support) in models.items():
        check_stop()
        assert seen[key, "A"] and seen[key, "calibration"]
        data = records.pop(key)
        _, old = dr.summarize(key, ids, data, support)
        witness.verify_single(old, expected)
        parents.extend(r for r in old if r["mode"] == "parent" and r["donor"] == 0)
        samples, _, scores, diff, _ = zip(*data, strict=True)
        effects, overlap_rows = analyze(key, ids, samples, np.stack(flags.pop(key), axis=-1),
                                        np.asarray(scores, float).T, np.array(diff))
        check_effects(effects, old)
        tables["effects"].extend(effects)
        tables["overlap"].extend(overlap_rows)
        tables["cuts"].extend(cut_rows(key, ids, fitted[key]))
    assert not flags and not expected and dr.baseline(parents) == previous["baseline"]
    assert [len(v) for v in tables.values()] == [844*4, 844*7*8, 844*7*4*3]
    summaries = []
    for name, rows in tables.items():
        summaries.extend(products(rows, name))
        with (folder/(name+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    output(folder, "products", summaries)
    dr.paired.write(folder/"summary.json", dict(parent=dr.q.PARENT, baseline=previous["baseline"],
                    backgrounds=BACKGROUNDS, scales=SCALES, references=844, images=12221,
                    coefficient=ag.OLD.RISK_THRESHOLD*ag.OLD.MAD_TO_SD,
                    g60_checks=2*12221, d54_checks=844*4*6, new_forwards=0))
    dr.paired.write(folder/"audit.json", dict(inputs=state["receipts"], samples=state["samples"],
                    outputs={p.name: sha(p) for p in folder.iterdir()}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

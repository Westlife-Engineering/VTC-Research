"""G45. CPU replay of merger-guided middle-layer reference selection."""

from __future__ import annotations

from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np

import binary_inputs as bi
from control import E, R, digest, get, sha
import gate_replay as gate
import map_store as maps
from paired import label, write
import reference_gate as ref
import refs
from runio import grouped, product, rows
from study import check_stop, info, path_for
from switches import blocks
from tables import output


PARENT = "b6_p_bin"
WITNESS = "r42_eight_independent"
PARENTS = ["R01", "G06", "D01", "D09", "Q09", "G42"]
PRED = ["R01", "G06"]
SAMPLES = ["support", "A", "calibration"]
ARMS = ["r45_near8", "r45_far8", "r45_near1", "r45_first1", "r45_cover8", "r45_first8"]
NEAR, FAR, ONE, FIRST, COVER, EIGHT = ARMS
CAP = {a: 1 if a in (ONE, FIRST) else 8 for a in ARMS}
OUTPUTS = ["fits.json", "cells.csv", "gates.csv", "usage.csv",
           "predictions.jsonl", "summary.json", "audit.json"]


def config():
    prior = get(E / "configs/G42.json")
    code = prior["code"] + ["refs.py", "test_query_library.py", "QUERY_LIBRARY.md"]
    return dict(prior, name="G45", program="query_library.py", decision="records/R45.md",
                parents=PARENTS, pred=PRED, arms=ARMS, code=list(dict.fromkeys(code)),
                reserve_bytes=1_600_000_000, outputs=OUTPUTS)


def choose(merger, order, omit=None):
    """Original donor indices in priority order. No middle rows enter this function."""
    n = len(merger)
    ids = np.asarray(order)
    assert merger.dtype == np.float32 and merger.shape == (n, 576)
    assert ids.dtype.kind in "iu" and np.array_equal(np.sort(ids), np.arange(n))
    if omit is not None:
        assert type(omit) is int and 0 <= omit < n
        ids = ids[ids != omit]
    d = merger[ids]
    assert len(ids) >= 8 and d.min() >= 0 and d.max() <= 2
    means = d.mean(axis=1, dtype=np.float64)
    near = np.argsort(means, kind="stable")[:8]
    far = np.argsort(-means, kind="stable")[:8]
    cover = [int(near[0])]
    best = d[cover[0]].copy()
    while len(cover) < 8:
        cost = np.minimum(d, best).sum(1, dtype=np.float64)
        cost[cover] = np.inf
        j = int(cost.argmin())
        cover.append(j)
        np.minimum(best, d[j], out=best)
    result = {NEAR: ids[near], FAR: ids[far], ONE: ids[near[:1]],
              FIRST: ids[:1], COVER: ids[cover], EIGHT: ids[:8]}
    assert all(len(set(v)) == len(v) == CAP[a] and (omit is None or omit not in v)
               for a, v in result.items())
    return result


def pool(d, chosen):
    """Reduce FP32 [donor, layer, cell, corner] independently at every corner."""
    assert d.ndim == 4 and d.shape[1:] == (3, 576, 4) and d.dtype == np.float32
    out = d[chosen].min(0).max(-1)
    assert out.min() >= 0 and out.max() <= 2
    return out


def support(normal, pairs, distances, order):
    n = len(normal)
    assert n in (12, 32) and normal.shape == (n, 4, 576) and normal.dtype == np.float32
    assert pairs.shape == (n, n, 576) and pairs.dtype == np.float32
    ii = np.arange(n)
    assert (pairs[ii, ii] == 2).all() and np.array_equal(pairs.min(1), normal[:, 0])
    assert len(distances) == 3
    for t in distances:
        assert t.shape == (n, n, 2304) and t.dtype == np.float32 and np.isposinf(t[ii, ii]).all()
        valid = t[~np.eye(n, dtype=bool)]
        assert valid.min() >= 0 and valid.max() <= 2
    data = {a: normal.copy() for a in ARMS}
    legacy = normal.copy()
    selections = {a: [] for a in ARMS}
    for j in range(n):
        chosen = choose(pairs[j], order, omit=j)
        available = [i for i in order if i != j]
        d = np.stack([layer[j] for layer in distances], axis=1).reshape(n, 3, 576, 4)
        assert np.array_equal(normal[j, 0], pairs[j, available].min(0))
        assert np.array_equal(normal[j, 1:], pool(d, available))
        old = [i for i in order[:8] if i != j]
        legacy[j, 1:] = pool(d, old)
        for arm, donors in chosen.items():
            selections[arm].append(donors.tolist())
            data[arm][j, 1:] = pool(d, donors)
            assert (data[arm][j, 1:] >= normal[j, 1:]).all()
        assert chosen[EIGHT].tolist() == available[:8] and chosen[FIRST].tolist() == available[:1]
        assert (data[EIGHT][j, 1:] <= legacy[j, 1:]).all()
        if len(old) == 8:
            assert np.array_equal(data[EIGHT][j], legacy[j])
    return data, legacy, selections


def _banks():
    root, _, status, _ = info("R00a1")
    review = get(root / "review.json")["details"]
    assert review["banks"] == sha(root / "products.json")
    cert = R / "bank/certified.json"
    assert sha(cert) == sha(R / "runs" / review["cpu"] / "review.json")
    return get(root / "products.json"), get(cert)["products"], status["receipt"]


def _load(key, records, stamp, certified, d09, d01, index):
    folder = R / "bank" / key
    ids = [r["id"] for r in records]
    n = len(ids)
    assert n == stamp["images"] == d09["n"] == d01["n"]
    assert digest(ids) == d01["ordered_id_hash"]
    assert sha(folder / "verified.json") == stamp["stamp"] == d09["source"]
    assert sha(folder / "normal.npy") == stamp["normal"] == certified == d09["normal"]
    rec = get(folder / "verified.json")
    assert rec["product"] == key and rec["keyset"] == d09["keyset"]
    assert [r["id"] for r in rec["refs"]] == ids
    for j, (source, row) in enumerate(zip(rec["refs"], records, strict=True)):
        query = index[row["id"]]
        assert row["role"] == query["role"] == "support" and row["label"] == 0
        assert source["image"] == row["sha256"] == query["image"] and query["key"] == key
        assert query["visual"] == source["visual_hash"] and query["support_index"] == j
        assert query["maxima"] is None and query["n"] == n
    pairfile = folder / "loo_pairs.npy"
    assert stamp["files"]["loo_pairs.npy"] == rec["files"]["loo_pairs.npy"]
    assert sha(pairfile) == stamp["files"]["loo_pairs.npy"]["sha"]
    pairs = np.load(pairfile, allow_pickle=False)
    order = d01["methods"]["random"]["order"]
    assert refs.plan(pairs, ids, "random", seed=42).tolist() == order
    distances = []
    for t in maps.TAPS:
        path = path_for("D09", f"out/{key}/tap{t}.npy")
        assert sha(path) == d09["taps"][str(t)]["sha"]
        distances.append(np.load(path, allow_pickle=False))
    normal = np.load(folder / "normal.npy", allow_pickle=False)
    data, legacy, picks = support(normal, pairs, distances, order)
    return normal, data, legacy, picks, order


def prepare(index, d09_state):
    stamps, certified, receipt = _banks()
    assert d09_state["receipts"] == {"R00a1": receipt}
    record = get(path_for("D09", "out/summary.json"))
    assert record["certificate"] == sha(R / "bank/certified.json")
    d09 = record["products"]
    orders = get(path_for("D01", "out/orders.json"))
    g42 = get(path_for("G42", "out/fits.json"))
    catalog = grouped(rows(["support"]))
    assert len(catalog) == 27 and sum(map(len, catalog.values())) == 844
    assert all(set(catalog) == set(x) for x in (stamps, certified, d09, orders, g42))
    settings, report = {}, {}
    for key, records in catalog.items():
        check_stop()
        raw, data, legacy, picks, order = _load(key, records, stamps[key], certified[key],
                                                d09[key], orders[key], index)
        anchors = {b: ref.estimate(raw[:, idx, :]) for b, idx in ref.bg.KEEP.items()}
        fit = {a: ref.estimate(x) for a, x in data.items()}
        old_fit = ref.estimate(legacy)
        old = g42[key]
        base = dict(n=len(raw), order=order, ids=orders[key]["ordered_id_hash"], source=certified[key],
                    anchors={b: ref.as_list(x) for b, x in anchors.items()})
        assert all(old[k] == v for k, v in base.items())
        assert old["fits"][WITNESS] == dict(values=ref.as_list(old_fit), normal=gate.sha_array(legacy))
        settings[key] = anchors, fit, order, old_fit
        report[key] = dict(**base, pairs=stamps[key]["files"]["loo_pairs.npy"]["sha"],
                           legacy=old["fits"][WITNESS], fits={})
        for a, x in data.items():
            used = np.bincount(np.asarray(picks[a]).ravel(), minlength=len(raw))
            assert used.sum() == len(raw) * CAP[a] and used.max() < len(raw)
            report[key]["fits"][a] = dict(values=ref.as_list(fit[a]), normal=gate.sha_array(x),
                                          cap=CAP[a], uses=used.tolist(), selection_sha=digest(picks[a]))
    return settings, report


def online(sim, order):
    """Use full-bank merger distances throughout. Return only transient single-query arrays."""
    full = maps.expand(sim)
    distance = np.float32(1) - np.clip(sim, -1., 1.)
    merger = distance[:, :576]
    d = distance[:, 576:].reshape(len(order), 3, 576, 4)
    selected = choose(merger, order)
    assert np.array_equal(merger.min(0), full[0]) and np.array_equal(pool(d, order), full[1:])
    data = {}
    for a, chosen in selected.items():
        x = full.copy()
        x[1:] = pool(d, chosen)
        assert np.array_equal(x, maps.middle_only(sim, sorted(chosen)))
        assert (x[1:] >= full[1:]).all()
        data[a] = x
    assert (data[ONE][1:] >= data[NEAR][1:]).all() and (data[ONE][1:] >= data[COVER][1:]).all()
    assert (data[FIRST][1:] >= data[EIGHT][1:]).all()
    return full, data, selected, merger, d


def _geometry(row, original, changed):
    gap = changed.astype(np.float64) - original
    assert gap.min() >= 0
    row.update(images=1, cells=gap.size, same_images=int(not gap.any()), same_cells=int((gap == 0).sum()),
               full_distance=float(original.sum(dtype=float)), subset_distance=float(changed.sum(dtype=float)),
               rise=float(gap.sum()))
    row["max_rise"] = max(row["max_rise"], float(gap.max()))


def _winners(d, ids):
    """Attribute each corner once. The input indices follow D01 tie priority."""
    return ids[d[ids].argmin(0)]


def _counts(winner, n):
    return np.bincount(winner.ravel(), minlength=n)


class Summary:
    def __init__(self):
        self.gates = defaultdict(Counter)
        self.cells = defaultdict(Counter)
        self.uses = {}
        self.orders = {}

    def update(self, bucket, order, peaks, full, data, selected, merger, d, outcomes, anchor, risk, witness):
        ids = np.asarray(order)
        n = len(ids)
        assert peaks.shape == (2,) and len(set(peaks)) == 2
        top = d.min(0)
        all_wins = _counts(_winners(d, ids), n)
        all_merger = _counts(_winners(merger, ids), n)
        first = set(selected[EIGHT])
        legacy = witness["branch"] == "H"
        legacy_risk = witness["signals"]["PKB0131"]
        for a in ARMS:
            key = (*bucket, a)
            self.orders[key] = order
            keep = ids[np.isin(ids, selected[a])]
            assert len(keep) == CAP[a]
            x = data[a]
            assert np.array_equal(x[0], full[0])
            proxy = merger[keep].min(0)
            for layer, old, new in zip(("merger_proxy", *maps.TAPS), full, (proxy, *x[1:]), strict=True):
                for field, ix in (("grid", slice(None)), ("peaks", peaks)):
                    _geometry(self.cells[(*key, str(layer), field)], old[ix], new[ix])
            win = _winners(d, keep)
            patches = _counts(win, n)
            hit = d[keep].min(0) == top
            chosen = np.zeros(n, dtype=np.int64)
            chosen[keep] = 1
            usage = self.uses.setdefault(key, np.zeros((9, n), dtype=np.int64))
            usage += np.stack((chosen, patches > 0, patches, _counts(win[:, peaks], n),
                               _counts(win[hit], n), all_wins, chosen * all_wins,
                               all_merger, chosen * all_merger))
            outcome = outcomes[a]
            value = outcome["signals"]["PKB0131"]
            fixed = ref.upper_bound(x, full, anchor)
            high = outcome["branch"] == "H"
            prior = risk >= gate.old.RISK_THRESHOLD
            fixed_high = fixed >= gate.old.RISK_THRESHOLD
            assert fixed + ref.GAP >= risk
            equal = x[1:] == full[1:]
            kept = equal[:, peaks].all(0)
            self.gates[key].update(
                images=1, high=int(high), original_high=int(prior), changed=int(high != prior),
                up=int(high and not prior), down=int(prior and not high), risk=value, risk_ref=risk,
                risk_delta=value-risk, fixed_high=int(fixed_high), fixed_risk=fixed,
                refit_changed=int(high != fixed_high), refit_up=int(high and not fixed_high),
                refit_down=int(fixed_high and not high), legacy_high=int(legacy),
                legacy_changed=int(high != legacy), legacy_up=int(high and not legacy),
                legacy_down=int(legacy and not high), legacy_risk_delta=value-legacy_risk,
                same_maps=int(equal.all()),
                same_middle_cells=int(equal.sum()), same_peaks=int(kept.sum()),
                both_peaks=int(kept.all()), same_first8_map=int(np.array_equal(x, data[EIGHT])),
                overlap_first8=len(set(keep) & first), chosen=len(keep), used=int((patches > 0).sum()),
                used_peaks=len(np.unique(win[:, peaks])), matching_corners=int(hit.sum()),
                covered_full_corners=int(all_wins[keep].sum()), covered_merger=int(all_merger[keep].sum()),
                merger_same=int((proxy == full[0]).sum()), merger_full=float(full[0].sum(dtype=float)),
                merger_distance=float(proxy.sum(dtype=float)),
                merger_rise=float((proxy.astype(float) - full[0]).sum()),
                middle_rise=float((x[1:].astype(float) - full[1:]).sum()))

    def records(self):
        common = ("dataset", "product", "role", "size", "arm")
        gates, cells, usage = [], [], []
        for key, row in sorted(self.gates.items()):
            name = dict(zip(common, key, strict=True))
            count, a = row["images"], key[-1]
            order = self.orders[key]
            n, cap = len(order), CAP[a]
            chosen, used, patches, peaks, matched, all_wins, covered, merger, kept = self.uses[key]
            assert chosen.sum() == row["chosen"] == cap * count and used.sum() == row["used"]
            assert (used <= chosen).all() and (chosen <= count).all() and (matched <= patches).all()
            assert peaks.sum() == count * 2 * 3 * 4 and patches.sum() == all_wins.sum() == count * 2304 * 3
            assert row["covered_full_corners"] == covered.sum() <= matched.sum() == row["matching_corners"]
            assert merger.sum() == count * 576 and kept.sum() == row["covered_merger"] <= row["merger_same"]
            assert row["high"] == row["original_high"] + row["up"] - row["down"]
            assert row["high"] == row["fixed_high"] + row["refit_up"] - row["refit_down"]
            assert row["high"] == row["legacy_high"] + row["legacy_up"] - row["legacy_down"]
            assert row["legacy_changed"] == row["legacy_up"] + row["legacy_down"]
            assert row["changed"] == row["up"] + row["down"]
            assert row["refit_changed"] == row["refit_up"] + row["refit_down"]
            assert row["same_maps"] <= row["both_peaks"] <= row["same_peaks"] / 2 <= count
            if a == EIGHT:
                assert row["same_first8_map"] == count
            middle_pool = cap if a in (FIRST, EIGHT) else n
            gates.append(dict(**name, **row, references=n, cap=cap, distinct=int((chosen > 0).sum()),
                              active=int((used > 0).sum()), max_frequency=int(chosen.max()),
                              effective_refs=float(chosen.sum() ** 2 / (chosen @ chosen)),
                              same_map_rate=row["same_maps"] / count, same_peak_rate=row["same_peaks"] / (2*count),
                              both_peak_rate=row["both_peaks"] / count, mean_used=row["used"] / count,
                              merger_mean_rise=row["merger_rise"] / (count*576),
                              middle_mean_rise=row["middle_rise"] / (count*3*576),
                              merger_bytes=n*576*3584*2, middle_bytes=cap*ref.BYTES_PER_IMAGE,
                              middle_pool_bytes=middle_pool*ref.BYTES_PER_IMAGE,
                              full_middle_bytes=n*ref.BYTES_PER_IMAGE,
                              mean_rows=0 if a in (FIRST, EIGHT) else n,
                              cover_trials=7*n if a == COVER else 0,
                              middle_pairs=cap*3*2304*2304, merger_pairs=n*576*576))
            for rank, j in enumerate(order, 1):
                usage.append(dict(**name, donor=j, rank=rank, images=count, chosen=int(chosen[j]),
                                  used=int(used[j]), patches=int(patches[j]), peak_patches=int(peaks[j]),
                                  matching=int(matched[j]), full_patches=int(all_wins[j]),
                                  covered_patches=int(covered[j]), full_merger=int(merger[j]),
                                  covered_merger=int(kept[j])))
        for key, row in sorted(self.cells.items()):
            count = self.gates[key[:-2]]["images"]
            assert row["images"] == count and row["cells"] == count * (576 if key[-1] == "grid" else 2)
            cells.append(dict(**dict(zip((*common, "layer", "field"), key, strict=True)), **row,
                              same_image_rate=row["same_images"] / count,
                              same_cell_rate=row["same_cells"] / row["cells"], mean_rise=row["rise"] / row["cells"]))
        assert len(cells) == 8 * len(gates)
        return dict(gates=gates, cells=cells, usage=usage)


def derive(item, group, gates, row, sim, settings, witness, summary):
    anchors, fits, order, old_fit = settings[product(item)]
    assert row["key"] == product(item) and row["visual"] == group[bi.LOW]["visual_hash"]
    assert row["support_index"] is None and gates["p"]["arm"] == PARENT and row["n"] == len(order)
    full, data, selected, merger, d = online(sim, order)
    risk = ref.check_anchors(full, anchors, gates)
    assert gate.sha_array(full) == row["maps"]
    # G42 used seven donors for eight LOO probes. Its query map is identical,
    # but its decision must be checked with that historical support calibration.
    assert ref.emit(WITNESS, data[EIGHT], old_fit, group) == witness
    outcomes = {a: ref.emit(a, data[a], fits[a], group) for a in ARMS}
    field = ref.bg.old.standardize(full[None].astype(float), anchors["p"]["layers"]).mean(1)[0]
    peaks = np.argsort(-field, kind="stable")[:2]
    bucket = (item["dataset"], item["product"], item["role"],
              label(item) if item["role"] == "A" else "calibration")
    summary.update(bucket, order, peaks, full, data, selected, merger, d, outcomes, anchors["p"], risk, witness)
    return outcomes.values()


def main(path):
    state = get(path)
    cfg = state["config"]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and cfg["kind"] == "replay" and cfg["name"] == "G45"
    assert cfg["parents"] == PARENTS and cfg["pred"] == PRED and cfg["arms"] == ARMS
    assert cfg["samples"] == SAMPLES and cfg["maps"] == "Q09" and cfg["outputs"] == OUTPUTS
    runs = {tag: info(tag) for tag in PARENTS}
    assert [r[0].name for r in runs.values()] == state["parents"]
    assert {k: r[2]["receipt"] for k, r in runs.items()} == state["receipts"]
    old = runs["G42"][1]
    assert old["parents"] == state["parents"][:-1] and old["samples"] == state["samples"]
    assert old["receipts"] == {k: state["receipts"][k] for k in PARENTS[:-1]}
    assert old["config"]["program"] == "donor_match.py" and WITNESS in old["config"]["arms"]
    assert runs["D01"][1]["config"]["seed"] == 42
    expected = blocks(runs["G42"][3], old["config"]["arms"])
    summary = Summary()
    folder = path.parent / "out"
    with maps.Evidence("Q09") as evidence, bi.Replay(folder, ARMS) as replay:
        settings, report = prepare(evidence.index, runs["D09"][1])
        write(folder / "fits.json", report)
        for i, ((item, group, gates), (sid, controls)) in enumerate(zip(bi.sources(state), expected, strict=True), 1):
            if i % 250 == 0:
                print(i, flush=True)
                check_stop()
            assert item["id"] == sid
            sim = evidence.read(item, full=True)["maxima"]
            replay.emit(item, derive(item, group, gates, evidence.index[sid], sim, settings,
                                     controls[WITNESS], summary))
    tables = summary.records()
    assert sum(r["images"] for r in tables["gates"]) == len(ARMS)*12221
    for name, table in tables.items():
        output(folder, name, table)
    replay.finish(state, anchor_checks=4*12221, legacy_checks=12221, baseline=PARENT, witness=WITNESS,
                  gate=gate.old.RISK_THRESHOLD, maps="Q09", support_products=len(report),
                  support_queries=sum(v["n"] for v in report.values()), new_forwards=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

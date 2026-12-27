"""G48. Cross G45 image selection with G42 within-cell donor identity."""

from __future__ import annotations

from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np

import binary_inputs as bi
from control import E, R, digest, get, sha
import donor_match as dm
import gate_replay as gate
import map_store as maps
from paired import label, write
import query_library as q
import reference_gate as ref
from runio import product
from study import check_stop, info, path_for
from switches import blocks
from tables import output


ARMS = ["r48_first8_joint", "r48_near8_joint", "r48_cover8_joint"]
SPECS = dict(zip(ARMS, (q.EIGHT, q.NEAR, q.COVER), strict=True))
FULL_J, OLD_J = "r42_full_joint", "r42_eight_joint"
PARENTS = [*q.PARENTS, "G45"]
PRED, SAMPLES = q.PRED, q.SAMPLES
OUTPUTS = ["fits.json", "cells.csv", "gates.csv", "predictions.jsonl", "summary.json", "audit.json"]


def config():
    prior = get(E / "configs/G45.json")
    code = prior["code"] + ["query_library.py", "donor_match.py", "test_cross_donor.py", "CROSS_DONOR.md"]
    return dict(prior, name="G48", program="cross_donor.py", decision="records/R48.md",
                parents=PARENTS, pred=PRED, arms=ARMS, code=list(dict.fromkeys(code)),
                reserve_bytes=1_000_000_000, outputs=OUTPUTS)


def crossed(full, independent, chosen, distances, order, omit=None):
    """One common donor for four corners, separately in each layer and cell."""
    assert distances.shape == (len(order), 3, 576, 4) and distances.dtype == np.float32
    available = [i for i in order if i != omit]
    original = [i for i in order[:8] if i != omit]
    assert list(chosen[q.EIGHT]) == available[:8]
    worst = distances.max(-1)

    def joint(ids):
        result = full.copy()
        result[1:] = worst[ids].min(0)
        assert (result[1:] >= full[1:]).all() and result[1:].max() <= 2
        return result

    result = {FULL_J: joint(available), OLD_J: joint(original)}
    for arm, parent in SPECS.items():
        ids = list(chosen[parent])
        assert len(set(ids)) == len(ids) == 8 and set(ids) <= set(available)
        x = independent[parent]
        assert np.array_equal(x[0], full[0]) and (x[1:] >= full[1:]).all()
        result[arm] = joint(ids)
        assert (result[arm] >= x).all() and (result[arm] >= result[FULL_J]).all()
    assert (result[ARMS[0]] <= result[OLD_J]).all()
    if omit not in order[:8]:
        assert np.array_equal(result[ARMS[0]], result[OLD_J])
    return result


def support(normal, pairs, distances, order):
    independent, legacy, picks = q.support(normal, pairs, distances, order)
    data = {a: independent[a] for a in SPECS.values()}
    data[q.WITNESS] = legacy
    buffers = {a: [] for a in (*ARMS, FULL_J, OLD_J)}
    for j in range(len(normal)):
        d = np.stack([t[j] for t in distances], axis=1).reshape(len(order), 3, 576, 4)
        selected = {a: picks[a][j] for a in SPECS.values()}
        x = {a: independent[a][j] for a in SPECS.values()}
        joint = crossed(normal[j], x, selected, d, order, omit=j)
        assert (joint[OLD_J] >= legacy[j]).all()
        for a, seq in buffers.items():
            seq.append(joint[a])
    data.update({a: np.stack(values) for a, values in buffers.items()})
    return data, picks


def online(sim, order):
    full, independent, chosen, _, d = q.online(sim, order)
    data = {a: independent[a] for a in SPECS.values()}
    data[q.WITNESS] = data[q.EIGHT]
    data.update(crossed(full, independent, chosen, d, order))
    return full, data


def risk(x, fit):
    return ref.route(x, fit)[2]["PKB0131"]


class Summary:
    def __init__(self):
        self.cells = defaultdict(Counter)
        self.gates = defaultdict(Counter)

    def observe(self, bucket, full, data, anchor, fits):
        field = ref.bg.old.standardize(full[None].astype(float), anchor["layers"]).mean(1)[0]
        peaks = np.argsort(-field, kind="stable")[:2]
        original = risk(full, anchor)
        legacy = risk(data[OLD_J], fits[OLD_J])
        cut = gate.old.RISK_THRESHOLD
        for a, parent in SPECS.items():
            key = (*bucket, a, parent)
            x, y = data[parent], data[a]
            before, after, fixed = risk(x, fits[parent]), risk(y, fits[a]), risk(y, fits[parent])
            assert fixed + ref.GAP >= before
            high, prior, base = after >= cut, before >= cut, original >= cut
            gate_row = self.gates[key]
            gate_row.update(
                images=1, high=int(high), original_high=int(base), independent_high=int(prior),
                changed=int(high != base), up=int(high and not base), down=int(base and not high),
                parent_changed=int(high != prior), parent_up=int(high and not prior),
                parent_down=int(prior and not high), fixed_high=int(fixed >= cut),
                refit_changed=int(high != (fixed >= cut)), legacy_high=int(legacy >= cut),
                legacy_changed=int(high != (legacy >= cut)), risk=after, risk_ref=original,
                independent_risk=before, fixed_risk=fixed, risk_delta=after-original,
                parent_risk_delta=after-before, legacy_risk_delta=after-legacy,
                same_map=int(np.array_equal(y, x)),
                independent_peaks=int((x[1:, peaks] == full[1:, peaks]).all(0).sum()),
                joint_peaks=int((y[1:, peaks] == full[1:, peaks]).all(0).sum()))
            for t, layer in enumerate(maps.TAPS, 1):
                for field_name, ix in (("grid", slice(None)), ("peaks", peaks)):
                    raw, whole, left, right = (z[t, ix].astype(float) for z in (full, data[FULL_J], x, y))
                    assert (raw <= left).all() and (left <= right).all() and (whole <= right).all()
                    self.cells[(*key, layer, field_name)].update(
                        images=1, cells=len(raw), full_distance=float(raw.sum()),
                        full_joint_distance=float(whole.sum()), independent_distance=float(left.sum()),
                        joint_distance=float(right.sum()), independent_same=int((left == raw).sum()),
                        joint_same=int((right == raw).sum()), full_joint_same=int((right == whole).sum()),
                        parent_same=int((right == left).sum()), independent_rise=float((left-raw).sum()),
                        joint_rise=float((right-raw).sum()), parent_rise=float((right-left).sum()),
                        joint_subset_rise=float((right-whole).sum()))

    def records(self):
        fields = ("dataset", "product", "role", "size", "arm", "parent")
        gates, cells = [], []
        for key, v in sorted(self.gates.items()):
            assert v["high"] == v["independent_high"] + v["parent_up"] - v["parent_down"]
            assert v["high"] == v["original_high"] + v["up"] - v["down"]
            assert v["parent_changed"] == v["parent_up"] + v["parent_down"]
            assert v["changed"] == v["up"] + v["down"]
            assert 0 <= v["joint_peaks"] <= v["independent_peaks"] <= 2*v["images"]
            gates.append(dict(zip(fields, key, strict=True), **v))
        for key, v in sorted(self.cells.items()):
            assert v["images"] == self.gates[key[:-2]]["images"]
            assert v["cells"] == v["images"] * (576 if key[-1] == "grid" else 2)
            assert v["joint_same"] <= v["independent_same"] <= v["cells"]
            cells.append(dict(zip((*fields, "layer", "field"), key, strict=True), **v))
        assert len(cells) == 6 * len(gates)
        return gates, cells


def prepare(index, d09, summary):
    # G45 authenticates R00a1 and D09 and verifies all four original LOO fields.
    settings, prior = q.prepare(index, d09)
    assert prior == get(path_for("G45", "out/fits.json"))
    legacy = get(path_for("G42", "out/fits.json"))
    result, report = {}, {}
    for key, (anchors, _, order, _) in settings.items():
        check_stop()
        source = prior[key]
        folder = R / "bank" / key
        assert sha(folder / "normal.npy") == source["source"] and sha(folder / "loo_pairs.npy") == source["pairs"]
        normal, pairs = (np.load(folder / name, allow_pickle=False) for name in ("normal.npy", "loo_pairs.npy"))
        taps = [np.load(path_for("D09", f"out/{key}/tap{t}.npy"), allow_pickle=False) for t in maps.TAPS]
        data, picks = support(normal, pairs, taps, order)
        fits = {a: ref.estimate(x) for a, x in data.items()}
        meta = {a: dict(values=ref.as_list(fits[a]), normal=gate.sha_array(x)) for a, x in data.items()}
        for a in (FULL_J, OLD_J, q.WITNESS):
            assert meta[a] == legacy[key]["fits"][a]
        for a, parent in SPECS.items():
            signature = digest(picks[parent])
            assert signature == source["fits"][parent]["selection_sha"]
            assert all(v == source["fits"][parent][k] for k, v in meta[parent].items())
            meta[a].update(parent=parent, selection_sha=signature, cap=8)
        result[key] = anchors, order, fits
        report[key] = dict(n=len(normal), order=order, ids=source["ids"], source=source["source"],
                           pairs=source["pairs"], fits=meta)
        bucket = (*key.split("/", 1), "support", "support")
        for j, raw in enumerate(normal):
            summary.observe(bucket, raw, {a: x[j] for a, x in data.items()}, anchors["p"], fits)
    return result, report


def derive(item, group, gates, row, sim, settings, old, previous, summary):
    key = product(item)
    anchors, order, fits = settings[key]
    assert row["key"] == key and row["visual"] == group[bi.LOW]["visual_hash"]
    assert row["support_index"] is None and row["n"] == len(order) and gates["p"]["arm"] == q.PARENT
    full, data = online(sim, order)
    assert gate.sha_array(full) == row["maps"]
    ref.check_anchors(full, anchors, gates)
    for controls, arms in ((previous, SPECS.values()), (old, (q.WITNESS, OLD_J, FULL_J))):
        for a in arms:
            assert ref.emit(a, data[a], fits[a], group) == controls[a], (item["id"], a)
    result = [ref.emit(a, data[a], fits[a], group) for a in ARMS]
    bucket = (item["dataset"], item["product"], item["role"],
              label(item) if item["role"] == "A" else "calibration")
    summary.observe(bucket, full, data, anchors["p"], fits)
    return result


def registry(state):
    cfg = state["config"]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and cfg["kind"] == "replay" and cfg["name"] == "G48"
    assert cfg["parents"] == PARENTS and cfg["pred"] == PRED and cfg["arms"] == ARMS
    assert cfg["samples"] == SAMPLES and cfg["maps"] == "Q09" and cfg["outputs"] == OUTPUTS
    runs = {tag: info(tag) for tag in PARENTS}
    assert [r[0].name for r in runs.values()] == state["parents"]
    assert {tag: r[2]["receipt"] for tag, r in runs.items()} == state["receipts"]
    for tag, parents, arms, program in (("G42", dm.PARENTS, dm.ARMS, "donor_match.py"),
                                        ("G45", q.PARENTS, q.ARMS, "query_library.py")):
        old = runs[tag][1]
        assert old["parents"] == [runs[t][0].name for t in parents] and old["samples"] == state["samples"]
        assert old["receipts"] == {t: state["receipts"][t] for t in parents}
        assert old["config"]["program"] == program and old["config"]["arms"] == arms
        assert old["config"]["pred"] == PRED and old["config"]["parents"] == parents
    assert runs["D01"][1]["config"]["seed"] == 42
    return runs


def main(path):
    state = get(path)
    runs = registry(state)
    old = blocks(runs["G42"][3], dm.ARMS)
    previous = blocks(runs["G45"][3], q.ARMS)
    folder = path.parent / "out"
    summary = Summary()
    with maps.Evidence("Q09") as evidence, bi.Replay(folder, ARMS) as replay:
        settings, report = prepare(evidence.index, runs["D09"][1], summary)
        write(folder / "fits.json", report)
        stream = zip(bi.sources(state), old, previous, strict=True)
        for i, ((item, group, gates), (sid, g42), (other, g45)) in enumerate(stream, 1):
            if i % 250 == 0:
                print(i, flush=True)
                check_stop()
            assert sid == item["id"] == other
            sim = evidence.read(item, full=True)["maxima"]
            replay.emit(item, derive(item, group, gates, evidence.index[sid], sim, settings, g42, g45, summary))
    gate_rows, cell_rows = summary.records()
    by_role = Counter()
    for row in gate_rows:
        by_role[row["role"], row["arm"]] += row["images"]
    sizes = {"support": 844, "A": 2381, "calibration": 9840}
    assert by_role == {(role, arm): n for role, n in sizes.items() for arm in ARMS}
    output(folder, "gates", gate_rows)
    output(folder, "cells", cell_rows)
    queries = len(replay.seen)
    replay.finish(state, anchor_checks=4*queries, maps="Q09", support_products=len(report),
                  support_queries=sizes["support"], g42_checks=3*queries, g45_checks=len(SPECS)*queries,
                  g42_witnesses=[q.WITNESS, OLD_J, FULL_J], g45_witnesses=list(SPECS.values()),
                  baseline=q.PARENT, gate=gate.old.RISK_THRESHOLD, new_forwards=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

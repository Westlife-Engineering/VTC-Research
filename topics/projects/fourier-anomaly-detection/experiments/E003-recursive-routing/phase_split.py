"""G51. Four balanced phases of shared versus staggered middle-layer donors."""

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


C = [f"r51_c{j}" for j in range(4)]
D = [f"r51_d{j}" for j in range(4)]
ARMS = C + D
PAIRS = list(zip(D, C, strict=True))
PARENTS = [*q.PARENTS, "G45"]
PRED, SAMPLES = q.PRED, q.SAMPLES
OUTPUTS = ["fits.json", "cells.csv", "gates.csv", "predictions.jsonl", "summary.json", "audit.json"]
LAYERS = np.arange(3)
ROTATION = (np.arange(4)[:, None] + LAYERS) % 4


def config():
    prior = get(E / "configs/G45.json")
    code = prior["code"] + ["query_library.py", "donor_match.py", "test_phase_split.py", "PHASE_SPLIT.md"]
    return dict(prior, name="G51", program="phase_split.py", decision="records/R51.md",
                parents=PARENTS, pred=PRED, arms=ARMS, code=list(dict.fromkeys(code)),
                reserve_bytes=2_000_000_000, outputs=OUTPUTS)


def plans(order, omit=None):
    """Return actual support indices [tap, k] per arm in D01 block order."""
    ids = np.asarray(order)
    n = len(ids)
    assert n in (12, 32) and ids.dtype.kind in "iu" and np.array_equal(np.sort(ids), np.arange(n))
    bank = ids.reshape(4, -1).copy()
    k = n // 4
    expected = np.ones(n, dtype=int)
    if omit is not None:
        assert type(omit) is int and 0 <= omit < n
        j, offset = divmod(int(np.flatnonzero(ids == omit)[0]), k)
        donor = bank[(j+1) % 4, offset]
        bank[j, offset] = donor
        expected[omit] = 0
        expected[donor] = 2
    same = np.repeat(bank[:, None, :], 3, axis=1)
    split = bank[ROTATION]
    for assignment in (same, split):
        for layer in LAYERS:
            assert np.array_equal(np.bincount(assignment[:, layer].ravel(), minlength=n), expected)
    assert all(len(set(p)) == k for p in bank)
    unions = [np.unique(p).size for p in split]
    if omit is None:
        assert unions == [3*k]*4
    else:
        assert sorted(unions) == [3*k-1, 3*k-1, 3*k, 3*k]
    return dict(zip(ARMS, [*same, *split], strict=True))


def fields(full, d, selected):
    """First minimize each corner across donors, then maximize over the four corners."""
    n = len(d)
    assert full.dtype == d.dtype == np.float32 and full.shape == (4, 576)
    assert n in (12, 32) and d.shape == (n, 3, 576, 4)
    assert np.array_equal(full[1:], d.min(0).max(-1)) and set(selected) == set(ARMS)
    ids = np.stack([selected[a] for a in ARMS])
    assert ids.shape == (8, 3, n//4) and ids.dtype.kind in "iu" and 0 <= ids.min() <= ids.max() < n
    assert np.all(ids[:4] == ids[:4, :1])
    assert np.array_equal(ids[4:], ids[ROTATION, LAYERS])
    common = np.stack([q.pool(d, p[0]) for p in ids[:4]])
    out = np.broadcast_to(full, (8, 4, 576)).copy()
    out[:4, 1:] = common
    out[4:, 1:] = common[ROTATION, LAYERS]
    assert np.isfinite(out).all() and (out >= full).all() and np.all(out[:, 0] == full[0])
    return dict(zip(ARMS, out, strict=True))


def support(normal, taps, order):
    """All original support queries, with the entire query image excluded."""
    n = len(order)
    assert normal.shape == (n, 4, 576) and normal.dtype == np.float32 and len(taps) == 3
    for t in taps:
        assert t.shape == (n, n, 2304) and t.dtype == np.float32
        assert np.isposinf(t[np.arange(n), np.arange(n)]).all()
    buffers = {a: normal.copy() for a in (*ARMS, q.EIGHT, q.WITNESS)}
    choices = []
    for i, full in enumerate(normal):
        d = np.stack([t[i] for t in taps], axis=1).reshape(n, 3, 576, 4)
        plan = plans(order, i)
        choices.append(plan)
        for a, x in fields(full, d, plan).items():
            buffers[a][i] = x
        first = [j for j in order if j != i][:8]
        old = [j for j in order[:8] if j != i]
        buffers[q.EIGHT][i, 1:] = q.pool(d, first)
        buffers[q.WITNESS][i, 1:] = q.pool(d, old)
        if n == 32:
            assert (buffers[C[0]][i] <= buffers[q.WITNESS][i]).all()
            if i not in order[:8]:
                assert np.array_equal(buffers[C[0]][i], buffers[q.EIGHT][i])
    return buffers, choices


def geometry(full, data, anchor):
    """Vectors in ARMS order. Measure geometry exclusively on the full support scale."""
    raw = np.stack([data[a] for a in ARMS])
    assert raw.shape == (8, 4, 576) and (raw >= full).all() and (raw[:, 0] == full[0]).all()
    base = gate.old.standardize(full[None].astype(float), anchor["layers"])[0]
    actual = gate.old.standardize(raw.astype(float), anchor["layers"])
    delta = (actual - base)[:, 1:]
    assert np.isfinite(delta).all() and (delta >= 0).all()
    for values in (raw[:, 1:], delta):
        assert np.array_equal(values[4:], values[ROTATION, LAYERS])
        for power in (1, 2):
            moments = values.astype(float)**power
            assert np.allclose(moments[:4].sum(0), moments[4:].sum(0), rtol=1e-13, atol=0)
    # The reference coordinates never move, even when the approximation changes the ranking.
    original = base.mean(0)
    z = actual.mean(1)
    peaks = np.argsort(-original, kind="stable")[:2]
    ranks = np.argsort(-z, axis=1, kind="stable")[:, :2]
    rise = np.take_along_axis(z, ranks, axis=1) - original[peaks]
    assert np.all(rise >= -ref.GAP)
    kept = (raw[:, 1:, :][:, :, peaks] == full[1:][:, peaks]).all(1)
    same = (ranks[:, :, None] == peaks).any(2).sum(1)
    gates = dict(max_rise=rise[:, 0], second_rise=rise[:, 1],
                 same_peaks=kept.sum(1), both_peaks=kept.all(1),
                 overlap_peaks=same, same_peak_set=same == 2, same_peak_order=(ranks == peaks).all(1))
    cells = {}
    for field, ix in (("grid", slice(None)), ("peaks", peaks)):
        err = delta[:, :, ix]
        e8, e16, e24 = err.transpose(1, 0, 2)
        ab, ac, bc = e8*e16, e8*e24, e16*e24
        cross = ab + ac + bc
        marginal = np.square(err).sum(1)
        total = np.square(err.sum(1))
        assert np.allclose(total, marginal + 2*cross, rtol=1e-12, atol=0)
        assert np.allclose(marginal[:4].sum(0), marginal[4:].sum(0), rtol=1e-12, atol=0)
        assert np.allclose((z-original)[:, ix], err.sum(1)/4, rtol=1e-11, atol=1e-11)
        largest = np.sort(err.sum(1)/4, axis=1)[:, -2:]
        values = dict(cross_8_16=ab.sum(1), cross_8_24=ac.sum(1), cross_16_24=bc.sum(1),
                      cross=cross.sum(1), marginal_sq=marginal.sum(1), total_sq=total.sum(1),
                      max_error=largest[:, 1], second_error=largest[:, 0])
        for j, layer in enumerate(maps.TAPS):
            hit = raw[:, j+1, ix] == full[j+1, ix]
            values[f"same_{layer}"] = hit.sum(1)
            values[f"error_{layer}"] = err[:, j].sum(1)
            values[f"square_{layer}"] = np.square(err[:, j]).sum(1)
        cells[field] = values
    return gates, cells


def risk(x, fit):
    return ref.route(x, fit)[2]["PKB0131"]


class Summary:
    def __init__(self):
        self.gates = defaultdict(Counter)
        self.cells = defaultdict(Counter)

    def observe(self, bucket, full, data, selected, anchor, fits, prior):
        stats, fields_by_region = geometry(full, data, anchor)
        reference = risk(full, anchor)
        scores = {a: risk(data[a], fits[a]) for a in ARMS}
        cut = gate.old.RISK_THRESHOLD
        for i, a in enumerate(ARMS):
            key = (*bucket, a)
            score = scores[a]
            fixed = risk(data[a], anchor)
            assert fixed + ref.GAP >= reference
            high = score >= cut
            distinct = np.unique(selected[a]).size
            cap = selected[a].shape[1]
            v = self.gates[key]
            v.update(images=1, union=distinct, collision=int(i >= 4 and distinct < 3*cap),
                     high=int(high), risk=score, risk_ref=reference, risk_delta=score-reference,
                     fixed_risk=fixed, **{k: x[i].item() for k, x in stats.items()})
            for name, other in (("original", reference), ("fixed", fixed), ("paired", scores[C[i % 4]])):
                was = other >= cut
                v.update({name+"_high": int(was), name+"_changed": int(high != was),
                          name+"_up": int(high and not was), name+"_down": int(was and not high)})
            if a == C[0]:
                for name, witness in (("g42", q.WITNESS), ("g45", q.EIGHT)):
                    old_score = risk(data[witness], prior[witness])
                    equal = np.array_equal(data[a], data[witness])
                    assert cap != 8 or bucket[2] == "support" or equal
                    v.update({name+"_same_map": int(equal), name+"_changed": int(high != (old_score >= cut)),
                              name+"_risk_delta": score-old_score})
            for field, values in fields_by_region.items():
                self.cells[(*key, field)].update(images=1, cells=576 if field == "grid" else 2,
                                                  **{k: x[i].item() for k, x in values.items()})

    def records(self, sizes):
        names = ("dataset", "product", "role", "size", "arm")
        gates, cells = [], []
        for key, v in sorted(self.gates.items()):
            a = key[-1]
            i = ARMS.index(a)
            n = sizes["/".join(key[:2])]
            cap = n // 4
            m = v["images"]
            for b in ("original", "fixed", "paired"):
                assert v["high"] == v[b+"_high"] + v[b+"_up"] - v[b+"_down"]
                assert v[b+"_changed"] == v[b+"_up"] + v[b+"_down"]
            assert v["paired_high"] == self.gates[(*key[:-1], C[i % 4])]["high"]
            assert v["both_peaks"]*2 <= v["same_peaks"] <= 2*m
            assert v["same_peak_order"] <= v["same_peak_set"] <= m
            assert v["union"] == (cap if i < 4 else 3*cap)*m - v["collision"]
            assert v["collision"] == (2*cap if i >= 4 and key[2] == "support" else 0)
            meta = dict(zip(names, key, strict=True), phase=i % 4, kind="C" if i < 4 else "D", cap=cap)
            gates.append(dict(**meta, **v, references=n, mean_union=v["union"]/m,
                              middle_bytes=cap*ref.BYTES_PER_IMAGE, full_middle_bytes=n*ref.BYTES_PER_IMAGE))
            for field in ("grid", "peaks"):
                row = self.cells[(*key, field)]
                assert row["images"] == m and row["cells"] == m*(576 if field == "grid" else 2)
                cells.append(dict(**meta, field=field, **row))
        assert len(cells) == len(self.cells) == 2*len(gates)
        return gates, cells


def prepare(index, d09, summary):
    settings, previous = q.prepare(index, d09)
    assert previous == get(path_for("G45", "out/fits.json"))
    stamps = get(path_for("D09", "out/summary.json"))["products"]
    configs, report = {}, {}
    for key, (anchors, first_fit, order, old_fit) in settings.items():
        check_stop()
        source = previous[key]
        normal_file = R / "bank" / key / "normal.npy"
        assert sha(normal_file) == source["source"]
        normal = np.load(normal_file, allow_pickle=False)
        taps = []
        for layer in maps.TAPS:
            path = path_for("D09", f"out/{key}/tap{layer}.npy")
            assert sha(path) == stamps[key]["taps"][str(layer)]["sha"]
            taps.append(np.load(path, allow_pickle=False))
        data, choices = support(normal, taps, order)
        prior = {q.EIGHT: first_fit[q.EIGHT], q.WITNESS: old_fit}
        assert gate.sha_array(data[q.EIGHT]) == source["fits"][q.EIGHT]["normal"]
        assert gate.sha_array(data[q.WITNESS]) == source["legacy"]["normal"]
        fits = {a: ref.estimate(data[a]) for a in ARMS}
        deployed = plans(order)
        configs[key] = anchors, order, fits, prior, deployed
        meta = {}
        for a in ARMS:
            ids = np.stack([x[a] for x in choices])
            meta[a] = dict(values=ref.as_list(fits[a]), normal=gate.sha_array(data[a]),
                           selection_sha=digest(ids.tolist()), blocks=deployed[a].tolist(),
                           distinct=[np.unique(row).size for row in ids])
        report[key] = dict(n=len(order), cap=len(order)//4, order=order, ids=source["ids"],
                           source=source["source"], fits=meta, anchors=source["anchors"])
        bucket = (*key.split("/", 1), "support", "support")
        for i, full in enumerate(normal):
            summary.observe(bucket, full, {a: x[i] for a, x in data.items()}, choices[i],
                            anchors["p"], fits, prior)
    return configs, report


def derive(item, group, gates, row, sim, settings, old, previous, summary):
    key = product(item)
    anchors, order, fits, prior, selected = settings[key]
    assert row["key"] == key and row["visual"] == group[bi.LOW]["visual_hash"]
    assert row["image"] == item["sha256"] and row["role"] == item["role"] in ("A", "calibration")
    assert row["support_index"] is None and row["n"] == len(order) and gates["p"]["arm"] == q.PARENT
    full, before, _, _, d = q.online(sim, order)
    assert gate.sha_array(full) == row["maps"]
    ref.check_anchors(full, anchors, gates)
    data = fields(full, d, selected)
    for witness, control in ((q.EIGHT, previous), (q.WITNESS, old)):
        data[witness] = before[q.EIGHT]
        assert ref.emit(witness, data[witness], prior[witness], group) == control[witness]
        if len(order) == 32:
            assert np.array_equal(data[C[0]], data[witness])
            assert gate.sha_array(data[C[0]]) == control[witness]["maps_sha"]
    bucket = (item["dataset"], item["product"], item["role"],
              label(item) if item["role"] == "A" else "calibration")
    summary.observe(bucket, full, data, selected, anchors["p"], fits, prior)
    return [ref.emit(a, data[a], fits[a], group) for a in ARMS]


def registry(state):
    cfg = state["config"]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and cfg["kind"] == "replay" and cfg["name"] == "G51"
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
    summary = Summary()
    folder = path.parent / "out"
    with maps.Evidence("Q09") as evidence, bi.Replay(folder, ARMS) as replay:
        settings, report = prepare(evidence.index, runs["D09"][1], summary)
        sizes = {k: v["n"] for k, v in report.items()}
        assert Counter(sizes.values()) == {32: 26, 12: 1}
        write(folder / "fits.json", report)
        stream = zip(bi.sources(state), old, previous, strict=True)
        for i, ((item, group, gates), (sid, g42), (other, g45)) in enumerate(stream, 1):
            if i % 250 == 0:
                print(i, flush=True)
                check_stop()
            assert sid == item["id"] == other
            sim = evidence.read(item, full=True)["maxima"]
            replay.emit(item, derive(item, group, gates, evidence.index[sid], sim, settings, g42, g45, summary))
    gates, cells = summary.records(sizes)
    by_role = Counter()
    for row in gates:
        by_role[row["role"], row["arm"]] += row["images"]
    counts = {"support": 844, "A": 2381, "calibration": 9840}
    assert by_role == {(role, a): n for role, n in counts.items() for a in ARMS}
    output(folder, "gates", gates)
    output(folder, "cells", cells)
    queries = len(replay.seen)
    replay.finish(state, anchor_checks=4*queries, maps="Q09", support_products=len(report),
                  support_queries=counts["support"], g42_checks=queries, g45_checks=queries,
                  c0_map_checks=sum(v["images"] for v in gates if v["arm"] == C[0]
                                    and v["cap"] == 8 and v["role"] != "support"),
                  baseline=q.PARENT, gate=gate.old.RISK_THRESHOLD, new_forwards=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

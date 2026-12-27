"""G56. Replay the four-field PKB gate on each Q56 block and recheck two G22 controls."""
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
import row_gate as rg
import row_verify as rv
from runio import grouped, product, rows
from study import check_stop, info, path_for
from switches import blocks
from tables import output
import width_features as wf


C = ["r56_" + m for m in wf.C]
W = ["r56_" + m for m in wf.W]
ARMS = C + W
PAIRS = list(zip(W, C, strict=True))
TYPICAL, WHOLE = "r22_typical_pkb", "r22_whole_pkb"
CONTROLS = {TYPICAL: "typical", WHOLE: "whole"}
ALL = [*ARMS, *CONTROLS]
PARENT = "b6_p_bin"
PARENTS = ["R01", "G06", "G17", "Q09", "D09", "D22", "Q22", "G22", "Q56"]
PRED = ["R01", "G06"]
SAMPLES = ["support", "A", "calibration"]
OUTPUTS = ["fits.json", "cells.csv", "gates.csv", "predictions.jsonl", "summary.json", "audit.json"]
CUT = gate.old.RISK_THRESHOLD


def config():
    prior = get(E / "configs/G22.json")
    code = prior["code"] + ["width_features.py", "width_verify.py", "test_width_gate.py", "WIDTH_GATE.md"]
    return dict(prior, name="G56", program="width_gate.py", decision="records/R56.md",
                parents=PARENTS, pred=PRED, arms=ARMS, code=list(dict.fromkeys(code)), maps="Q56",
                outputs=OUTPUTS, reserve_bytes=1_800_000_000)


def registry(state):
    cfg = state["config"]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and cfg["kind"] == "replay"
    assert cfg["name"] == "G56" and cfg["maps"] == "Q56" and cfg["arms"] == ARMS
    assert cfg["parents"] == PARENTS and cfg["pred"] == PRED and cfg["samples"] == SAMPLES
    assert cfg["outputs"] == OUTPUTS and wf.ALL == wf.C + wf.W
    runs = {t: info(t) for t in PARENTS}
    assert [x[0].name for x in runs.values()] == state["parents"]
    assert {t: x[2]["receipt"] for t, x in runs.items()} == state["receipts"]
    for t in ("Q09", "Q22", "Q56", "G22"):
        assert runs[t][1]["samples"] == state["samples"]
    source = runs["Q56"][1]["config"]
    assert source["basis"] == wf.fingerprint() and source["map_pool"] == "full"
    assert source["arms"] == list(wf.ALL) and source["maps"] == "Q22"
    assert runs["Q22"][0].name in runs["Q56"][1]["parent_run_ids"]
    old = runs["G22"][1]
    assert old["config"]["program"] == "row_gate.py" and old["config"]["arms"] == rg.names("G22")
    assert old["config"]["parents"] == PARENTS[:-2] and old["config"]["pred"] == PRED
    assert old["parents"] == state["parents"][:-2]
    assert old["receipts"] == {t: state["receipts"][t] for t in PARENTS[:-2]}
    return runs


def read_maps(item, sources, full, n, omit=None):
    """Bind both reduced maps to the same actual query and the original Q09 field."""
    import width_verify as wv
    _, q22, q56 = sources
    base, old, row = [s.index[item["id"]] for s in sources]
    expected = (item["id"], product(item), item["role"], item["sha256"], n, omit)
    assert tuple(base[k] for k in ("id", "key", "role", "image", "n", "support_index")) == expected
    assert (omit is not None) == (item["role"] == "support")
    for k in ("id", "key", "role", "image", "n", "support_index", "signature", "visual"):
        assert row[k] == old[k] == base[k]
    assert row["query"] == old["query"] and len(row["query"]) == 3
    assert all(wv.valid_sha(s) for s in row["query"])
    assert row["merger"] == old["merger"] == gate.sha_array(full[0])
    d, prior = q56.read(item), q22.read(item)
    assert d.dtype == prior.dtype == full.dtype == np.float32
    assert d.shape == wv.SHAPE == (25, 576) and prior.shape == rv.SHAPE and full.shape == (4, 576)
    assert gate.sha_array(d[0]) == gate.sha_array(prior[0]) == row["merger"]
    data = {}
    for i, (a, mode) in enumerate(zip(ARMS, wf.ALL, strict=True)):
        x = wv.four(d, mode)
        assert np.array_equal(x[1:], d[1+3*i:4+3*i])
        data[a] = x
    for a, m in CONTROLS.items():
        data[a] = rv.four(prior, m)
    assert all(x.dtype == np.float32 and x.shape == full.shape and np.array_equal(x[0], full[0])
               for x in data.values())
    return data


def peak_stats(original, ranked, prefix):
    """Use the lower position first for tied peaks. Identities refer to cells, not values."""
    peaks = np.argsort(-original, kind="stable")[:2]
    top = np.argsort(-ranked, axis=1, kind="stable")[:, :2]
    overlap = (top[:, :, None] == peaks).any(2).sum(1)
    shift = np.take_along_axis(ranked, top, axis=1) - original[peaks]
    stats = dict(max_rise=shift[:, 0], second_rise=shift[:, 1],
                 overlap_peaks=overlap, same_peak_set=overlap == 2,
                 same_peak_order=(top == peaks).all(1), same_max=top[:, 0] == peaks[0])
    return {prefix+k: v for k, v in stats.items()}


def geometry(full, data, anchor, fits):
    """Compare signed errors at fixed coordinates. Both signs are admissible after projection."""
    raw = np.stack([data[a] for a in ALL])
    assert raw.shape == (len(ALL), 4, 576) and np.all(raw[:, 0] == full[0])
    for x in (raw, full):
        assert x.dtype == np.float32 and 0 <= x.min() and x.max() <= 2
    base = gate.old.standardize(full[None].astype(float), anchor["layers"])[0]
    frozen = gate.old.standardize(raw.astype(float), anchor["layers"])
    layers = tuple(np.concatenate([fits[a]["layers"][i] for a in ALL]) for i in (0, 1))
    fitted = gate.old.standardize(raw.astype(float), layers)
    original = base.mean(0)
    peaks = np.argsort(-original, kind="stable")[:2]
    same = (raw[:, 1:, :][:, :, peaks] == full[1:][:, peaks]).all(1)
    stats = dict(same_peaks=same.sum(1), both_peaks=same.all(1),
                 **peak_stats(original, frozen.mean(1), ""),
                 **peak_stats(original, fitted.mean(1), "refit_"))

    # The fourth component below is the mean of all FOUR fields, including unchanged merger.
    delta = raw.astype(float) - full
    errors = np.concatenate((delta[:, 1:], delta.mean(1, keepdims=True)), axis=1)
    z = np.concatenate(((frozen-base)[:, 1:], (frozen.mean(1)-original)[:, None]), axis=1)
    cells = {}
    for region, ix in (("grid", slice(None)), ("peaks", peaks)):
        values = {}
        for name, block in (("raw_", errors), ("", z)):
            x = block[:, :, ix]
            for key, v in (("error", x), ("absolute", np.abs(x)), ("square", x*x),
                           ("positive", x > 0), ("negative", x < 0), ("same", x == 0)):
                values[name+key] = v.sum(axis=2)
        cells[region] = values
    return stats, cells


def transition(name, before, after):
    was, high = before >= CUT, after >= CUT
    return {name+"_high": int(was), name+"_changed": int(was != high),
            name+"_up": int(high and not was), name+"_down": int(was and not high)}


def risk(x, fit):
    return ref.route(x, fit)[2]["PKB0131"]


class Summary:
    def __init__(self):
        self.gates = defaultdict(Counter)
        self.cells = defaultdict(Counter)

    def observe(self, bucket, full, data, anchor, fits, records=None, parent=None):
        assert (records is None) == (parent is None) == (bucket[2] == "support")
        stats, cells = geometry(full, data, anchor, fits)
        original = risk(full, anchor)
        scores = {a: risk(data[a], fits[a]) for a in ALL}
        for i, a in enumerate(ALL):
            key = (*bucket, a)
            score = scores[a]
            fixed = risk(data[a], anchor)
            v = self.gates[key]
            v.update(images=1, high=int(score >= CUT), risk=score, risk_ref=original, fixed_risk=fixed,
                     risk_delta=score-original, abs_difference=abs(score-original),
                     score_images=int(records is not None), **{k: x[i].item() for k, x in stats.items()})
            for name, before, after in (("original", original, score), ("projection", original, fixed),
                                        ("fixed", fixed, score), ("typical", scores[TYPICAL], score),
                                        ("whole", scores[WHOLE], score)):
                v.update(transition(name, before, after))
            if a in W:
                v.update(transition("paired", scores[C[i % 4]], score))
            if records is not None:
                r = records[a]
                assert r["signals"]["PKB0131"] == score and (r["branch"] == "H") == (score >= CUT)
                delta = r["score"] - parent["score"]
                assert parent["signals"]["PKB0131"] == original
                if r["branch"] == parent["branch"]:
                    assert delta == 0
                v.update(score_delta=delta, score_absolute=abs(delta), score_changed=int(delta != 0))
            for region, values in cells.items():
                for j, layer in enumerate((*maps.TAPS, "mean")):
                    self.cells[(*key, region, str(layer))].update(
                        images=1, cells=576 if region == "grid" else 2,
                        **{k: x[i, j].item() for k, x in values.items()})

    def records(self, sizes):
        gates, cells = [], []
        cols = ("dataset", "product", "role", "size", "arm")
        for key, v in sorted(self.gates.items()):
            a, m = key[-1], v["images"]
            n = sizes["/".join(key[:2])]
            assert m == self.gates[(*key[:-1], TYPICAL)]["images"]
            assert v["score_images"] == (0 if key[2] == "support" else m)
            for name in ("original", "projection", "fixed", "typical", "whole", "paired"):
                if name == "paired" and a not in W:
                    continue
                target = "fixed_high" if name == "projection" else "high"
                assert v[target] == v[name+"_high"] + v[name+"_up"] - v[name+"_down"]
                assert v[name+"_changed"] == v[name+"_up"] + v[name+"_down"]
            for prefix in ("", "refit_"):
                assert v[prefix+"same_peak_order"] <= v[prefix+"same_peak_set"] <= m
            meta = dict(zip(cols, key, strict=True), phase=ARMS.index(a) % 4 if a in ARMS else -1,
                        kind=CONTROLS.get(a, "C" if a in C else "W"))
            gates.append(dict(**meta, **v, references=n, middle_bytes=n*ref.BYTES_PER_IMAGE//4,
                              full_middle_bytes=n*ref.BYTES_PER_IMAGE))
            for region in ("grid", "peaks"):
                for layer in ("8", "16", "24", "mean"):
                    row = self.cells[(*key, region, layer)]
                    assert row["images"] == m and row["cells"] == m*(576 if region == "grid" else 2)
                    for p in ("raw_", ""):
                        assert sum(row[p+k] for k in ("positive", "negative", "same")) == row["cells"]
                    cells.append(dict(**meta, field=region, layer=layer, **row))
        assert len(cells) == len(self.cells) == 8*len(gates)
        return gates, cells


def fit_product(normal, data, previous):
    """Replay G22 support fits and estimate each candidate in isolation."""
    anchors = {b: ref.estimate(normal[:, idx]) for b, idx in ref.bg.KEEP.items()}
    assert rg.fit(normal)[1] == previous["full"]
    fits, report = {}, {}
    for a in ALL:
        x = data[a]
        assert x.shape == normal.shape and x.dtype == np.float32 and np.array_equal(x[:, 0], normal[:, 0])
        if a in CONTROLS:
            assert rg.fit(x)[1] == previous[CONTROLS[a]]
        fits[a] = ref.estimate(x)
        report[a] = dict(values=ref.as_list(fits[a]), normal=gate.sha_array(x), examples=len(x))
    return anchors, fits, report


def prepare(sources, summary):
    d09 = get(path_for("D09", "out/summary.json"))["products"]
    d22 = get(path_for("D22", "out/summary.json"))["products"]
    prior = get(path_for("G22", "out/fits.json"))
    support = grouped(rows(["support"]))
    assert set(support) == set(d09) == set(d22) == set(prior) and len(prior) == 27
    settings, report = {}, {}
    for key, group in support.items():
        check_stop()
        meta, old = d22[key], prior[key]
        n = len(group)
        assert n == meta["n"] == old["n"] == d09[key]["n"] and n in (12, 32)
        assert digest([r["id"] for r in group]) == meta["ids"] == old["ids"]
        assert meta["whole"] == old["whole"]
        folder = R / "bank" / key
        assert sha(folder / "normal.npy") == d09[key]["normal"] == meta["normal"]
        assert sha(folder / "verified.json") == d09[key]["source"]
        bank = get(folder / "verified.json")
        assert bank["product"] == key and bank["revision"] == gate.MODEL
        assert bank["files"]["bank.safetensors"]["sha"] == meta["bank"]
        normal = np.load(folder / "normal.npy", allow_pickle=False)
        assert normal.dtype == np.float32 and normal.shape == (n, 4, 576)
        samples = []
        for j, (r, entry) in enumerate(zip(group, bank["refs"], strict=True)):
            row = sources[0].index[r["id"]]
            assert r["label"] == 0 and r["role"] == "support" and row["signature"] is None
            assert r["id"] == entry["id"] and r["sha256"] == entry["image"]
            assert row["visual"] == entry["visual_hash"]
            samples.append(read_maps(r, sources, normal[j], n, j))
        data = {a: np.stack([x[a] for x in samples]) for a in ALL}
        anchors, fits, stats = fit_product(normal, data, old["models"])
        report[key] = dict(n=n, source=meta["normal"], ids=meta["ids"], fits=stats,
                           anchors={b: ref.as_list(f) for b, f in anchors.items()})
        settings[key] = n, anchors, fits
        bucket = (*key.split("/", 1), "support", "support")
        for full, sample in zip(normal, samples, strict=True):
            summary.observe(bucket, full, sample, anchors["p"], fits)
    return settings, report


def derive(item, group, gates, sources, settings, old, summary):
    n, anchors, fits = settings[product(item)]
    base = sources[0].index[item["id"]]
    assert item["role"] in ("A", "calibration")
    assert base["visual"] == group[bi.LOW]["visual_hash"]
    assert base["signature"] == digest({k: group[bi.LOW][k] for k in gate.SIGNATURE})
    full = maps.expand(sources[0].read(item, full=True)["maxima"])
    assert gate.sha_array(full) == base["maps"]
    ref.check_anchors(full, anchors, gates)
    parent = gates["p"]
    expected = ref.emit(PARENT, full, anchors["p"], group)
    assert all(parent[k] == v for k, v in expected.items())
    data = read_maps(item, sources, full, n)
    records = {a: ref.emit(a, data[a], fits[a], group) for a in ALL}
    for a in CONTROLS:
        assert records[a] == old[a]
    bucket = (item["dataset"], item["product"], item["role"],
              label(item) if item["role"] == "A" else "calibration")
    summary.observe(bucket, full, data, anchors["p"], fits, records, parent)
    return [records[a] for a in ARMS]


def main(path):
    import width_verify as wv
    state = get(path)
    runs = registry(state)
    old = blocks(runs["G22"][3], rg.names("G22"))
    summary = Summary()
    folder = path.parent / "out"
    with (maps.Evidence("Q09") as q09, rv.RowEvidence("Q22") as q22,
          wv.WidthEvidence("Q56") as q56, bi.Replay(folder, ARMS) as replay):
        assert q09.index.keys() == q22.index.keys() == q56.index.keys()
        sources = q09, q22, q56
        settings, report = prepare(sources, summary)
        sizes = {k: v["n"] for k, v in report.items()}
        assert Counter(sizes.values()) == {32: 26, 12: 1}
        write(folder / "fits.json", report)
        for i, ((item, group, gates), (sid, witness)) in enumerate(zip(bi.sources(state), old, strict=True), 1):
            if i % 250 == 0:
                check_stop()
                print(i, flush=True)
            assert sid == item["id"]
            replay.emit(item, derive(item, group, gates, sources, settings, witness, summary))
    gates, cells = summary.records(sizes)
    counts = Counter()
    for row in gates:
        counts[row["role"], row["arm"]] += row["images"]
    expected = {"support": 844, "A": 2381, "calibration": 9840}
    assert counts == {(role, a): n for role, n in expected.items() for a in ALL}
    output(folder, "gates", gates)
    output(folder, "cells", cells)
    queries = len(replay.seen)
    replay.finish(state, maps="Q56", basis=wf.fingerprint(), anchor_checks=4*queries,
                  g22_checks=len(CONTROLS)*queries, support_products=len(report),
                  support_queries=expected["support"], controls=list(CONTROLS),
                  baseline=PARENT, gate=CUT, new_forwards=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

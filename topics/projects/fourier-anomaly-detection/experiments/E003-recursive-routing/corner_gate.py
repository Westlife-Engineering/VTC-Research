"""G62. Compare aligned and staggered corner phases using actual Q62 fields."""
from __future__ import annotations

from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np

import binary_inputs as bi
from control import E, R, digest, get, sha
import corner_verify as cv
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
import width_gate as wg


C = [f"r62_c{j}" for j in range(4)]
D = [f"r62_d{j}" for j in range(4)]
ARMS = C + D
PAIRS = list(zip(D, C, strict=True))
TYPICAL, WHOLE, PARENT = wg.TYPICAL, wg.WHOLE, wg.PARENT
CYCLE = "r22_cycle_pkb"
WITNESSES = {C[0]: CYCLE, TYPICAL: TYPICAL, WHOLE: WHOLE}
ALL = [*ARMS, TYPICAL, WHOLE]
PHASES = {a: tuple((i + (t if a in D else 0)) % 4 for t in range(3)) for i, a in enumerate(ARMS)}
PARENTS = [*wg.PARENTS[:-1], "Q62"]
PRED, OUTPUTS = wg.PRED, wg.OUTPUTS
CUT, NEAR = wg.CUT, .1


def config():
    prior = get(E / "configs/G22.json")
    extra = ["width_gate.py", "width_features.py", "corner_probe.py", "corner_verify.py", "CORNER_PROBE.md",
             "test_corner_probe.py", "test_corner_gate.py", "CORNER_GATE.md"]
    return dict(prior, name="G62", program="corner_gate.py", decision="records/R62.md", maps="Q62",
                parents=PARENTS, pred=PRED, arms=ARMS, code=list(dict.fromkeys(prior["code"] + extra)),
                outputs=OUTPUTS, reserve_bytes=1_800_000_000)


def registry(state):
    cfg = state["config"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and cfg["kind"] == "replay"
    assert cfg["name"] == "G62" and cfg["maps"] == "Q62" and cfg["arms"] == ARMS
    assert cfg["parents"] == PARENTS and cfg["pred"] == PRED and cfg["outputs"] == OUTPUTS
    assert cfg["samples"] == wg.SAMPLES
    runs = {tag: info(tag) for tag in PARENTS}
    assert [x[0].name for x in runs.values()] == state["parents"]
    assert {t: x[2]["receipt"] for t, x in runs.items()} == state["receipts"]
    for tag in ("Q09", "Q22", "Q62", "G22"):
        assert runs[tag][1]["samples"] == state["samples"]
    old = runs["G22"][1]
    assert old["config"]["program"] == "row_gate.py" and old["config"]["arms"] == rg.names("G22")
    assert old["config"]["pred"] == PRED and old["config"]["parents"] == PARENTS[:-2]
    assert old["parents"] == state["parents"][:-2]
    assert old["receipts"] == {t: state["receipts"][t] for t in PARENTS[:-2]}
    q = runs["Q62"][1]
    assert q["config"]["map_pool"] == "full" and q["config"]["maps"] == "Q22"
    assert runs["Q22"][0].name in q["parent_run_ids"]
    return runs["G22"][3]


def read_maps(item, sources, full, bank, omit=None):
    _, q22, q62 = sources
    base, old, row = [s.index[item["id"]] for s in sources]
    assert base["n"] == bank["n"] and base["support_index"] == omit
    for k in ("id", "key", "image", "role", "support_index", "n", "visual", "signature"):
        assert base[k] == old[k]
    assert base["key"] == product(item) and row["merger"] == gate.sha_array(full[0])
    prior, d = q22.read(item), q62.read(item)
    cv.check_row(row, item, old, bank["bank"], d, rv.four(prior, "cycle"), False)
    data = {a: cv.four(d, phases) for a, phases in PHASES.items()}
    data.update({a: rv.four(prior, mode) for a, mode in wg.CONTROLS.items()})
    assert data[C[0]].tobytes() == rv.four(prior, "cycle").tobytes()
    return data


def fit_product(normal, data, old):
    """Refit all arms on the same n held-out normal images, including the three witnesses."""
    assert rg.fit(normal)[1] == old["full"]
    anchors = {b: ref.estimate(normal[:, idx]) for b, idx in ref.bg.KEEP.items()}
    fits, audit = {}, {}
    for a in ALL:
        x = data[a]
        assert x.shape == normal.shape and x.dtype == np.float32 and np.array_equal(x[:, 0], normal[:, 0])
        if a in WITNESSES:
            assert rg.fit(x)[1] == old["cycle" if a == C[0] else wg.CONTROLS[a]]
        fit = fits[a] = ref.estimate(x)
        audit[a] = dict(values=ref.as_list(fit), normal=gate.sha_array(x), examples=len(x), phases=PHASES.get(a))
    for j, a in enumerate(D):
        for t in range(3):
            partner = C[(j+t) % 4]
            for i in (0, 1):
                assert fits[a]["layers"][i][0, t+1, 0] == fits[partner]["layers"][i][0, t+1, 0]
    return anchors, fits, audit


def geometry(full, data, anchor, fits):
    """Use one original support scale. The three-layer marginal and cross terms precede division by 16."""
    raw = np.stack([data[a] for a in ALL])
    assert raw.dtype == full.dtype == np.float32 and raw.shape == (10, 4, 576)
    assert 0 <= raw.min() <= raw.max() <= 2 and np.all(raw[:, 0] == full[0])
    # Small negative roundoff is retained in the diagnostics, including support CPU vs GPU differences.
    diff = raw[:, 1:].astype(float) - full[1:]
    assert diff.min() >= -1.e-5
    e = diff / anchor["layers"][1][:, 1:]
    for t in range(3):
        idx = (np.arange(4)+t) % 4
        for x in (raw[:, t+1], e[:, t]):
            # This exact permutation proves equality of all four marginal values at every position.
            assert np.array_equal(x[4:8], x[idx])
    base = gate.old.standardize(full[None].astype(float), anchor["layers"]).mean(1)[0]
    fixed = gate.old.standardize(raw.astype(float), anchor["layers"]).mean(1)
    layers = tuple(np.concatenate([fits[a]["layers"][i] for a in ALL]) for i in (0, 1))
    fitted = gate.old.standardize(raw.astype(float), layers).mean(1)
    peaks = np.argsort(-base, kind="stable")[:2]
    kept = (diff[:, :, peaks] == 0).all(1)
    stats = dict(same_peaks=kept.sum(1), both_peaks=kept.all(1),
                 **wg.peak_stats(base, fixed, ""), **wg.peak_stats(base, fitted, "refit_"))
    cells = {}
    for field, ix in (("grid", slice(None)), ("peaks", peaks)):
        err = e[:, :, ix]
        x, y, z = err.transpose(1, 0, 2)
        xy, xz, yz = x*y, x*z, y*z
        cross = xy+xz+yz
        marginal = np.square(err).sum(1)
        total = np.square(err.sum(1))
        assert np.all(np.abs(total-marginal-2*cross) <= 1.e-12*(1+marginal))
        assert np.allclose(marginal[:4].sum(0), marginal[4:8].sum(0), rtol=1.e-13, atol=0)
        assert np.allclose(fixed[:, ix], base[ix]+err.sum(1)/4, rtol=1.e-12, atol=1.e-10)
        values = dict(cross_8_16=xy.sum(1), cross_8_24=xz.sum(1), cross_16_24=yz.sum(1),
                      cross=cross.sum(1), marginal_sq=marginal.sum(1), total_sq=total.sum(1),
                      square=total.sum(1)/16, error=err.sum((1, 2))/4)
        for t, layer in enumerate(maps.TAPS):
            values[f"same_{layer}"] = (err[:, t] == 0).sum(1)
            values[f"negative_{layer}"] = (err[:, t] < 0).sum(1)
            values[f"error_{layer}"] = err[:, t].sum(1)
            values[f"square_{layer}"] = np.square(err[:, t]).sum(1)
        cells[field] = values
    return stats, cells


class Summary:
    def __init__(self):
        self.gates = defaultdict(Counter)
        self.cells = defaultdict(Counter)

    def observe(self, bucket, full, data, anchor, fits, records=None, parent=None):
        assert (records is None) == (parent is None) == (bucket[2] == "support")
        stats, fields = geometry(full, data, anchor, fits)
        original = wg.risk(full, anchor)
        nearby = abs(original-CUT) <= NEAR
        scores = {a: wg.risk(data[a], fits[a]) for a in ALL}
        for i, a in enumerate(ALL):
            key = (*bucket, a)
            score = scores[a]
            fixed = wg.risk(data[a], anchor)
            v = self.gates[key]
            v.update(images=1, high=int(score >= CUT), risk=score, risk_ref=original, fixed_risk=fixed,
                     risk_delta=score-original, abs_difference=abs(score-original),
                     near_cut=int(abs(score-CUT) <= NEAR), fixed_near_cut=int(abs(fixed-CUT) <= NEAR),
                     original_near_cut=int(nearby), near_tie=int(abs(score-CUT) <= ref.GAP),
                     original_near_changed=int(nearby and (original >= CUT) != (score >= CUT)),
                     original_near_up=int(nearby and original < CUT <= score),
                     original_near_down=int(nearby and score < CUT <= original),
                     score_images=int(records is not None), **{k: x[i].item() for k, x in stats.items()})
            for name, before, after in (("original", original, score), ("projection", original, fixed),
                                        ("fixed", fixed, score), ("typical", scores[TYPICAL], score),
                                        ("whole", scores[WHOLE], score)):
                v.update(wg.transition(name, before, after))
            if a in D:
                paired = scores[C[D.index(a)]]
                v.update(wg.transition("paired", paired, score))
                changed = (paired >= CUT) != (score >= CUT)
                v.update(paired_near_changed=int(abs(paired-CUT) <= NEAR and changed),
                         paired_original_near_changed=int(nearby and changed))
            if parent is not None:
                r = records[a]
                assert r["signals"]["PKB0131"] == score and parent["signals"]["PKB0131"] == original
                delta = r["score"]-parent["score"]
                assert r["branch"] != parent["branch"] or delta == 0
                v.update(score_delta=delta, score_absolute=abs(delta), score_changed=int(delta != 0))
            for field, values in fields.items():
                self.cells[(*key, field)].update(images=1, cells=576 if field == "grid" else 2,
                                                  **{k: x[i].item() for k, x in values.items()})

    def records(self, sizes):
        cols = ("dataset", "product", "role", "size", "arm")
        gates, cells = [], []
        for key, v in sorted(self.gates.items()):
            a, m = key[-1], v["images"]
            assert m == self.gates[(*key[:-1], C[0])]["images"]
            assert v["score_images"] == (0 if key[2] == "support" else m)
            assert v["near_tie"] <= v["near_cut"] <= m
            assert v["original_near_changed"] == v["original_near_up"] + v["original_near_down"]
            assert v["original_near_changed"] <= min(v["original_near_cut"], v["original_changed"])
            if a in D:
                paired = self.gates[(*key[:-1], C[D.index(a)])]
                assert v["paired_high"] == paired["high"]
                assert v["paired_near_changed"] <= min(paired["near_cut"], v["paired_changed"])
                assert v["paired_original_near_changed"] <= min(v["original_near_cut"], v["paired_changed"])
            for name in ("original", "projection", "fixed", "typical", "whole", "paired"):
                if name == "paired" and a not in D:
                    continue
                high = v["fixed_high" if name == "projection" else "high"]
                assert high == v[name+"_high"] + v[name+"_up"] - v[name+"_down"]
                assert v[name+"_changed"] == v[name+"_up"] + v[name+"_down"]
            n = sizes["/".join(key[:2])]
            meta = dict(zip(cols, key, strict=True), phase=ARMS.index(a) % 4 if a in ARMS else -1,
                        kind=wg.CONTROLS.get(a, "C" if a in C else "D"))
            gates.append(dict(**meta, **v, references=n, middle_bytes=n*ref.BYTES_PER_IMAGE//4,
                              full_middle_bytes=n*ref.BYTES_PER_IMAGE))
            for field in ("grid", "peaks"):
                row = self.cells[(*key, field)]
                assert row["images"] == m and row["cells"] == m*(576 if field == "grid" else 2)
                cells.append(dict(**meta, field=field, **row))
        assert len(cells) == len(self.cells) == 2*len(gates)
        return gates, cells


def prepare(sources, summary):
    d09 = get(path_for("D09", "out/summary.json"))["products"]
    d22 = get(path_for("D22", "out/summary.json"))["products"]
    prior = get(path_for("G22", "out/fits.json"))
    banks = get(sources[2].root / "corner_banks.json")
    support = grouped(rows(["support"]))
    assert set(support) == set(banks) == set(d09) == set(d22) == set(prior) and len(prior) == 27
    settings, report = {}, {}
    for key, group in support.items():
        check_stop()
        bank, old, meta = banks[key], prior[key], d22[key]
        cv.bank_record(bank, group)
        assert bank["key"] == key and bank["n"] == old["n"] == meta["n"] == d09[key]["n"]
        assert bank["ids"] == old["ids"] == meta["ids"] and old["whole"] == meta["whole"]
        assert bank["source"] == meta["bank"]
        assert bank["layers"] == [meta["fields"][k]["source"] for k in cv.FIELDS]
        assert all(bank["positions"][0] == meta["fields"][k]["methods"]["cycle"]["positions"]
                   for k in cv.FIELDS)
        folder = R / "bank" / key
        assert sha(folder / "normal.npy") == meta["normal"] == d09[key]["normal"]
        assert sha(folder / "verified.json") == d09[key]["source"]
        refs = get(folder / "verified.json")["refs"]
        normal = np.load(folder / "normal.npy", allow_pickle=False)
        assert normal.shape == (len(group), 4, 576) and normal.dtype == np.float32
        samples = []
        for j, (r, entry) in enumerate(zip(group, refs, strict=True)):
            assert r["role"] == "support" and r["label"] == 0
            assert r["id"] == entry["id"] and r["sha256"] == entry["image"]
            assert sources[0].index[r["id"]]["visual"] == entry["visual_hash"]
            samples.append(read_maps(r, sources, normal[j], bank, j))
        data = {a: np.stack([sample[a] for sample in samples]) for a in ALL}
        anchors, fits, audit = fit_product(normal, data, old["models"])
        settings[key] = bank, anchors, fits
        report[key] = dict(n=len(group), source=meta["normal"], bank=bank["bank"], ids=bank["ids"],
                           fits=audit, anchors={b: ref.as_list(f) for b, f in anchors.items()})
        bucket = (*key.split("/", 1), "support", "support")
        for x, sample in zip(normal, samples, strict=True):
            summary.observe(bucket, x, sample, anchors["p"], fits)
    return settings, report


def derive(item, group, gates, sources, settings, old, summary):
    bank, anchors, fits = settings[product(item)]
    base = sources[0].index[item["id"]]
    assert item["role"] in ("A", "calibration") and base["visual"] == group[bi.LOW]["visual_hash"]
    assert base["signature"] == digest({k: group[bi.LOW][k] for k in gate.SIGNATURE})
    full = maps.expand(sources[0].read(item, full=True)["maxima"])
    assert gate.sha_array(full) == base["maps"]
    ref.check_anchors(full, anchors, gates)
    parent = gates["p"]
    assert all(parent[k] == v for k, v in ref.emit(PARENT, full, anchors["p"], group).items())
    data = read_maps(item, sources, full, bank)
    records = {a: ref.emit(a, data[a], fits[a], group) for a in ALL}
    for a, witness in WITNESSES.items():
        assert dict(records[a], arm=witness) == old[witness]
    bucket = (item["dataset"], item["product"], item["role"],
              label(item) if item["role"] == "A" else "calibration")
    summary.observe(bucket, full, data, anchors["p"], fits, records, parent)
    return [records[a] for a in ARMS]


def main(path):
    state = get(path)
    old = blocks(registry(state), rg.names("G22"))
    summary = Summary()
    folder = path.parent / "out"
    with (maps.Evidence("Q09") as q09, rv.RowEvidence("Q22") as q22,
          cv.CornerEvidence("Q62") as q62, bi.Replay(folder, ARMS) as replay):
        assert q09.index.keys() == q22.index.keys() == q62.index.keys()
        sources = q09, q22, q62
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
    assert sum(replay.counts.values()) == 97_768
    output(folder, "gates", gates)
    output(folder, "cells", cells)
    queries = len(replay.seen)
    replay.finish(state, maps="Q62", anchor_checks=4*queries, g22_checks=len(WITNESSES)*queries,
                  cycle_checks=queries, witnesses=WITNESSES, support_products=len(report),
                  support_queries=expected["support"], baseline=PARENT, gate=CUT, near_band=NEAR,
                  numerical_band=ref.GAP, new_forwards=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

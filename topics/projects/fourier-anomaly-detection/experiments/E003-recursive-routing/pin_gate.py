"""G84. Fixed two-cell queries of withheld layers, replaying only measured LF/UB inputs."""
from __future__ import annotations

from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np

import alignment_gate as ag
import binary_inputs as bi
import gate_replay as g
import map_store as maps
import paired
from paired import check
from runio import grouped, product, rows
import study as st
import two_peak as tp


FULL = "r64_all_ub"
BASE = {"b": "r64_no16_ub", "a": "r84_a_base"}
KEEP = {"b": (0, 1, 3), "a": (0,)}
ADD = {"b": (2,), "a": (1, 2, 3)}
CHANGES = ("pin", "shift", "upper")
MODES = ("base", *CHANGES, "full")
SPECS = {BASE["a"]: ("a", "base"), **{f"r84_{k}_{m}": (k, m) for k in BASE for m in CHANGES}}
ARMS = list(SPECS)
PRED = ["R01", "G06", "G60", "G64"]
PARENTS = [*PRED, "D09", "Q09"]
FILES = ["predictions.jsonl", "summary.json", "audit.json", "fits.json", "geometry.csv", "dispatch.csv"]
CODE = [*tp.CODE, "two_peak.py", "alignment_gate.py", "alignment_core.py",
        "test_alignment_gate.py", "test_two_peak.py", "test_pin_gate.py", "stage_pin_gate.py",
        "PIN_GATE.md", "stage_b01.py", "designs.py"]
TOTAL = {"support": 844, "A": 2381, "calibration": 9840}


def config():
    return dict(name="G84", kind="replay", program="pin_gate.py", decision="records/R84.md",
                samples=list(TOTAL), parents=PARENTS, pred=PRED, arms=ARMS, outputs=FILES,
                code=CODE, reserve_bytes=1_500_000_000)


def arm(key, mode):
    if mode == "base":
        return BASE[key]
    if mode == "full":
        return FULL
    check(mode in CHANGES and key in BASE, "unknown intervention")
    return f"r84_{key}_{mode}"


def _top(x):
    # Input raster order resolves all ties, including the second/third boundary.
    i, j, h = np.argsort(-x, kind="stable")[:3]
    return [int(i), int(j)], float(x[i]+x[j]), int(x[i] == x[j]), int(x[j] == x[h])


def nominate(base):
    """Only the available channels participate in nomination. Accept A or A,8,24."""
    check(base.dtype == np.float32 and base.shape in ((1, 576), (3, 576))
          and 0 <= base.min() <= base.max() <= 2, "base fields")
    return _top(base.sum(axis=0, dtype=np.float64))


def complete(value, read):
    """The two-cell part of pin and shift. No access to the omitted 574 cells."""
    check(read.dtype == np.float32 and read.shape in ((1, 2), (3, 2))
          and 0 <= read.min() <= read.max() <= 2, "two-cell supplement")
    return float(value+read.sum(dtype=np.float64))


def measure(d):
    """One full four-map witness. The proposed scores use sparse slices of it."""
    check(isinstance(d, np.ndarray) and d.dtype == np.float32 and d.shape == (4, 576)
          and 0 <= d.min() <= d.max() <= 2, "expected FP32 four-field distances")
    t = d.sum(axis=0, dtype=np.float64)
    final, full, tie, edge = _top(t)
    check(full == tp.peaks(d, tp.KEEP["all"]), "G64 full field")
    out = {}
    for key in BASE:
        ids, base, first, second = nominate(d[list(KEEP[key])])
        if key == "b":
            check(base == tp.peaks(d, tp.KEEP["no16"]), "G64 no16 field")
        shifted = [(i+288) % 576 for i in ids]
        pin = complete(base, d[np.ix_(ADD[key], ids)])
        shift = complete(base, d[np.ix_(ADD[key], shifted)])
        tops = [_top(d[i].astype(np.float64)) for i in ADD[key]]
        upper = base+sum(row[1] for row in tops)
        v = dict(base=base, pin=pin, shift=shift, upper=upper, full=full)
        # On the archived FP32 (1 - cosine) lattice all these short sums are exact in FP64.
        boost, move = pin-base, full-pin
        check(base <= pin <= full <= upper and base <= shift <= upper
              and pin == float(t[ids].sum()) and full-base == boost+move,
              "pin decomposition, upper bound or FP64 identity")
        common = len(set(ids) & set(final))
        check(common < 2 or move == 0., "same pair, unequal score")
        out[key] = dict(values=v, nominees=ids, shifted=shifted, final=final,
                        upper_ids=[r[0] for r in tops], common=common,
                        ties=dict(base_top_tie=first, base_edge_tie=second, full_top_tie=tie,
                                  full_edge_tie=edge, upper_top_tie=int(any(r[2] for r in tops)),
                                  upper_edge_tie=int(any(r[3] for r in tops))))
    return out


def check_sparse(sim, measured):
    """Reduce the actual nominated Q09 patch columns with a separate distance-first formula."""
    for key, entry in measured.items():
        for mode, ids in (("pin", entry["nominees"]), ("shift", entry["shifted"])):
            value = entry["values"]["base"]
            for layer in ADD[key]:
                for i in ids:
                    start = 576 + (layer-1)*2304 + 4*i
                    cols = sim[:, start:start+4]
                    check(cols.shape[1] == 4, "sparse patch input")
                    value += float((np.float32(1)-np.clip(cols, -1., 1.)).min(axis=0).max())
            check(value == entry["values"][mode], "direct patch reduction")


def fit(measures):
    check(len(measures) in (12, 32), "support count")
    result = {}
    for key in BASE:
        for mode in MODES:
            x = np.array([z[key]["values"][mode] for z in measures], dtype=np.float64)
            center = float(np.median(x))
            mad = float(np.median(np.abs(x-center)))
            check(np.isfinite(x).all() and mad > 0, "invalid support pool or zero MAD")
            cut = center+g.old.RISK_THRESHOLD*g.old.MAD_TO_SD*mad
            stats = dict(median=center, mad=mad, cut=cut, score_sha=g.sha_array(x),
                         support_high=int((x >= cut).sum()))
            check(result.setdefault(arm(key, mode), stats) == stats, "inconsistent full witness")
    return result


def validate(item, d, measured, gates, blocks):
    original, _, _, archive = blocks
    high = ag.validate(item, d, *blocks, gates[FULL]["cut"])
    check(high == (measured["b"]["values"]["full"] >= gates[FULL]["cut"]), "G64 full decision")
    value, cut = measured["b"]["values"]["base"], gates[BASE["b"]]["cut"]
    action = bi.HIGH if value >= cut else bi.LOW
    row = bi.copy_action(original[action], BASE["b"], value >= cut, action, dict(pool=value, cut=cut))
    row.update(maps_sha=g.sha_array(d[list(KEEP["b"])]), action_source="R01", readout_source="R01")
    check(archive[BASE["b"]] == row, "G64 no16 action witness")


def derive(d, measured, gates, original):
    full_sha = g.sha_array(d)
    for name, (key, mode) in SPECS.items():
        data = measured[key]
        value, cut = data["values"][mode], gates[name]["cut"]
        high = bool(value >= cut)
        action = bi.HIGH if high else bi.LOW
        row = bi.copy_action(original[action], name, high, action, dict(pool=value, cut=cut))
        row.update(group=key, mode=mode, nominees=data["nominees"], maps_sha=full_sha,
                   action_source="R01", readout_source="R01", base_sha=g.sha_array(d[list(KEEP[key])]))
        if mode == "base":
            ids = []
        elif mode == "upper":
            ids = data["upper_ids"]
        else:
            ids = [data["nominees" if mode == "pin" else "shifted"] for _ in ADD[key]]
        row["supplement_ids"] = ids
        row["supplement_sha"] = (g.sha_array(np.stack([d[i, j] for i, j in zip(ADD[key], ids, strict=True)]))
                                 if ids else None)
        check(all(row[k] == original[action][k] for k in bi.SOURCE), "readout mismatch")
        yield row


QUANTITIES = ("base", "pin", "shift", "full", "upper", "total_gain", "boost", "move",
              "shift_gain", "upper_slack", "shift_minus_pin")


def geometry(z, key, cuts):
    v, ids, common = z["values"], z["nominees"], z["common"]
    final = z["final"]
    total, boost, move = v["full"]-v["base"], v["pin"]-v["base"], v["full"]-v["pin"]
    r = dict(n=1, **v, **z["ties"], total_gain=total, boost=boost, move=move,
             shift_gain=v["shift"]-v["base"], upper_slack=v["upper"]-v["full"],
             shift_minus_pin=v["shift"]-v["pin"], common=common,
             hit0=int(common == 0), hit1=int(common == 1), hit2=int(common == 2),
             hit_first=int(final[0] in ids), hit_second=int(final[1] in ids),
             same_order=int(ids == final), shifted_common=len(set(final) & set(z["shifted"])),
             moved_no_loss=int(common < 2 and move == 0), move_positive=int(move > 0),
             upper_tight=int(v["upper"] == v["full"]), shift_above_full=int(v["shift"] > v["full"]),
             pin_equal_shift=int(v["pin"] == v["shift"]))
    # The original full and base thresholds separately define an ordered chain of tests.
    for ref in ("base", "full"):
        c = cuts[arm(key, ref)]["cut"]
        b, p, h, u = (v[m] >= c for m in ("base", "pin", "full", "upper"))
        check(b <= p <= h <= u, "non-nested fixed gate tests")
        counters = dict(base_high=int(b), pin_high=int(p), upper_low=int(not u),
                        boost_cross=int(p and not b), move_cross=int(h and not p),
                        unresolved=int(u and not p), unresolved_low=int(u and not h),
                        move_on_misses=move*int(h and not p))
        r.update({"at_"+ref+"_"+k: x for k, x in counters.items()})
    return r


def decisions(v, key, mode, cuts):
    x, c = v[mode], cuts[arm(key, mode)]["cut"]
    h = x >= c
    r = dict(n=1, high=int(h), equal=int(x == c))
    for ref in ("base", "full"):
        threshold = cuts[arm(key, ref)]["cut"]
        old = v[ref] >= threshold
        fixed = x >= threshold
        fields = dict(high=int(old), fixed_high=int(fixed), fixed_equal=int(x == threshold),
                      fixed_up=int(fixed and not old), fixed_down=int(old and not fixed),
                      refit_up=int(h and not fixed), refit_down=int(fixed and not h),
                      canceled=int(old == h and old != fixed),
                      up=int(h and not old), down=int(old and not h))
        r.update({ref+"_"+k: value for k, value in fields.items()})
    return r


class Diagnostics:
    def __init__(self):
        self.geos = defaultdict(Counter)
        self.routes = defaultdict(Counter)
        self.counts = Counter()
        self.witness = defaultdict(Counter)

    def observe(self, item, measured, cuts):
        ds, prod, role = item["dataset"], item["product"], item["role"]
        size = paired.label(item) if role == "A" else role
        check(prod != "*" and role in TOTAL, "unknown stratum")
        self.counts[role] += 1
        for key in BASE:
            data = measured[key]
            geo = geometry(data, key, cuts)
            detail = {m: decisions(data["values"], key, m, cuts) for m in MODES}
            if key == "b":
                for mode in ("base", "full"):
                    self.witness[product(item), mode, role].update(n=1, high=detail[mode]["high"])
            for p in (prod, "*"):
                strata = ds, p, role, size, key
                self.geos[strata].update(geo)
                for mode in MODES:
                    self.routes[(*strata, mode)].update(detail[mode])

    def geometry(self):
        for (ds, p, role, size, key), c in sorted(self.geos.items()):
            n = c["n"]
            check(c["hit0"]+c["hit1"]+c["hit2"] == n
                  and c["common"] == c["hit_first"]+c["hit_second"], "peak counts")
            for ref in ("at_base_", "at_full_"):
                check(c[ref+"pin_high"]+c[ref+"upper_low"]+c[ref+"unresolved"] == n
                      and c[ref+"unresolved"] == c[ref+"move_cross"]+c[ref+"unresolved_low"],
                      "certificate counts")
            yield dict(dataset=ds, product=p, role=role, size=size, group=key, **c,
                       **{"mean_"+k: c[k]/n for k in QUANTITIES})

    def dispatch(self):
        for (ds, p, role, size, key, mode), c in sorted(self.routes.items()):
            n = c["n"]
            check(n == self.geos[ds, p, role, size, key]["n"], "different denominators")
            for ref in ("base_", "full_"):
                check(c["high"]-c[ref+"high"] == c[ref+"up"]-c[ref+"down"]
                      == c[ref+"fixed_up"]-c[ref+"fixed_down"]+c[ref+"refit_up"]-c[ref+"refit_down"],
                      "unbalanced gate flips")
            yield dict(dataset=ds, product=p, role=role, size=size, group=key, mode=mode,
                       arm=arm(key, mode), **c, high_rate=c["high"]/n)

    def verify(self, archive, replay):
        check(self.counts == TOTAL, "incomplete coverage")
        for prod, bank in archive.items():
            for mode, source in (("base", "no16"), ("full", "all")):
                for role in TOTAL:
                    expected = bank["gates"][source]["roles"][role]
                    c = self.witness[prod, mode, role]
                    check(all(c[k] == expected[k] for k in ("n", "high")), "G64 role mismatch")
        for name, (key, mode) in SPECS.items():
            for role, n in TOTAL.items():
                rows_ = [r for (_, p, t, _, g0, m), r in self.routes.items()
                         if p == "*" and (t, g0, m) == (role, key, mode)]
                check(sum(r["n"] for r in rows_) == n, "incomplete dispatch")
                if role != "support":
                    observed = sum(v for (_, _, t, _, a, b), v in replay.dispatch.items()
                                   if t == role and a == name and b == "H")
                    check(sum(r["high"] for r in rows_) == observed, "action count")


def registry(state):
    check(state["config"] == config() and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
          and PRED == ag.PRED and TOTAL == ag.TOTAL, "configuration, CPU or source order")
    runs = {tag: st.info(tag) for tag in PARENTS}
    samples = {role: st.sha(st.manifest(role)) for role in TOTAL}
    query = {k: samples[k] for k in ("A", "calibration")}
    check(state["samples"] == samples and state["parents"] == [r[0].name for r in runs.values()]
          and state["receipts"] == {k: r[2]["receipt"] for k, r in runs.items()}, "G84 ancestry")
    specs = {}
    for tag, (_, f, _, paths) in runs.items():
        cfg = f["config"]
        roles = query if tag in bi.CORE else {"support": samples["support"]} if tag == "D09" else samples
        check(cfg["name"] == tag and f["samples"] == roles, "parent samples")
        for k, h in f.get("receipts", {}).items():
            if k in runs:
                check(state["receipts"][k] == h, "cross-source ancestry")
        if tag not in PRED:
            continue
        if tag == "R01":
            check(cfg["model"] == g.MODEL and cfg["size"] == 672 and cfg["k"] == 192
                  and cfg["backend"] == "sdpa" and cfg["dtype"] == "BF16" and not cfg["tf32"]
                  and cfg["readout"] == "all; FP32 log_softmax Yes 9454 - No 2753"
                  and cfg["write_cache"] and not cfg["cache_run"] and not cfg["audit"], "R01 setup")
            arms = cfg["arms"]
        else:
            arms = st.get(st.path_for(tag, "out/summary.json"))["arms"]
            parents = {"G06": ["R01"], "G60": tp.af.PARENTS, "G64": tp.PARENTS}[tag]
            expected = {"G06": list(tp.ld.sg.bg.ARMS), "G60": tp.af.ARMS, "G64": tp.ARMS}[tag]
            check(arms == expected and cfg["parents"] == parents
                  and set(f["receipts"]) == set(parents), "witness definition")
            if tag in ("G60", "G64"):
                check(f["code"][cfg["program"]] == state["code"][cfg["program"]], "source drift")
        check(paths and all(Path(p).name == "predictions.jsonl" for p in paths), "source files")
        specs[tag] = paths, arms
    r01 = runs["R01"][0]
    proof = st.get(r01/"review.json")["details"]["cache_index"]
    check(st.sha(r01/"cache_index.json") == proof and runs["Q09"][1]["config"]["prompt_source"] == r01.name,
          "Q09 prompt source")
    items = paired.manifests(st.manifest("A"), st.manifest("calibration"))
    prompts = st.get(r01/"cache_index.json")
    check(prompts.keys() == items.keys() and len(items) == 12221, "prompt roster")
    return items, specs, prompts, proof


def support(evidence, stats):
    # G64 verifies the D09 certificate, original LOO files, Q09 IDs and G60 affine identity.
    certified = tp.prepare(evidence)
    archive = st.get(st.path_for("G64", "out/fits.json"))
    check(archive.keys() == certified.keys(), "G64 product mismatch")
    output = {}
    for name, records in grouped(rows(["support"])).items():
        st.check_stop()
        cert, old = certified[name], archive[name]
        path = st.R/"bank"/name/"normal.npy"
        check(st.sha(path) == cert["source"] and all(old[k] == cert[k] for k in ("n", "source", "ids")),
              "support fingerprint")
        d = np.load(path, allow_pickle=False)
        check(d.shape == (len(records), 4, 576), "LOO shape")
        measures = [measure(d0) for d0 in d]
        gates = fit(measures)
        for source, target in (("all", FULL), ("no16", BASE["b"])):
            reference, original = old["gates"][source], cert["gates"][source]
            check(all(original[k] == reference[k] for k in ("layers", "loo_sha", "cut", "median", "mad"))
                  and all(gates[target][k] == reference[k] for k in ("median", "mad", "cut"))
                  and gates[target]["support_high"] == reference["roles"]["support"]["high"],
                  "G64 LOO identity")
        for record, z in zip(records, measures, strict=True):
            check(evidence.index[record["id"]]["maxima"] is None and record["label"] == 0, "support row")
            stats.observe(record, z, gates)
        output[name] = dict(n=len(records), source=cert["source"], ids=cert["ids"], gates=gates)
    return output, archive


def main(path):
    state = st.get(path)
    items, specs, prompts, proof = registry(state)
    stats, sparse = Diagnostics(), set()
    out = path.parent/"out"
    with maps.Evidence("Q09") as evidence, bi.Replay(out, ARMS) as replay:
        banks, archive = support(evidence, stats)
        for i, (rec, blocks) in enumerate(ag.aligned(items, specs)):
            if i % 500 == 0:
                st.check_stop()
                print(i, flush=True)
            name, sid = product(rec), rec["id"]
            gates = banks[name]["gates"]
            d = tp.ld.query_maps(evidence, rec, prompts[sid], blocks[0][g.P61], banks[name]["n"])
            measured = measure(d)
            sample = name, rec["role"]
            if sample not in sparse:
                check_sparse(evidence.read(rec, full=True)["maxima"], measured)
                sparse.add(sample)
            validate(rec, d, measured, gates, blocks)
            replay.emit(rec, derive(d, measured, gates, blocks[0]))
            stats.observe(rec, measured, gates)
    stats.verify(archive, replay)
    check(len(sparse) == 54, "direct sparse witnesses")
    paired.write(out/"fits.json", banks)
    ag._write(out/"geometry.csv", stats.geometry())
    ag._write(out/"dispatch.csv", stats.dispatch())
    replay.finish(state, cache_index=proof, new_forwards=0, reference_checks=len(items)*2,
                  role_counts=stats.counts, sparse_query_checks=len(sparse), support_queries=TOTAL["support"],
                  keep=KEEP, supplement=ADD, shift=288, threshold=g.old.RISK_THRESHOLD,
                  mad_to_sd=g.old.MAD_TO_SD)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

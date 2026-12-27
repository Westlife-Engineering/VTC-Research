"""G64. Equal-weight two-peak gate, deleting a single middle tap and changing H only."""
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

import affine_gate as af
import binary_inputs as bi
import gate_replay as g
import joint_diagnostics as jd
import layer_drop as ld
import map_store as maps
import paired
from paired import check
from runio import grouped, product, rows
import study as st
import switches as sw


KEEP = {k: ld.KEEP[k] for k in ("all", "no8", "no16", "no24")}
HIGH = {"ub": bi.HIGH, "j": jd.JOINT}
SPECS = {f"r64_{d}_{h}": (d, h) for d in KEEP for h in HIGH}
ARMS = list(SPECS)
PRED = ["R01", "G06", "R12", "G18", "G60"]
PARENTS = [*PRED, "D09", "Q09"]
FILES = ["predictions.jsonl", "summary.json", "audit.json", "fits.json"]
CODE = ["stage_two_peak.py", "test_two_peak.py", "TWO_PEAK.md", "gate_replay.py", "paired.py",
        "binary_inputs.py", "binary_gate.py", "simple_gate.py", "reference_gate.py",
        "switches.py", "dual_memory.py", "low_action.py", "two_cuts.py", "layer_drop.py",
        "joint_diagnostics.py", "test_joint_diagnostics.py", "support_pairs.py", "map_store.py",
        "affine_gate.py", "match_gate.py"]


def config():
    return dict(name="G64", kind="replay", program="two_peak.py", decision="records/R64.md",
                samples=["support", "A", "calibration"], parents=PARENTS, pred=PRED, arms=ARMS,
                outputs=FILES, code=CODE, reserve_bytes=1_200_000_000)


def peaks(d, keep, *, single=False):
    """FP32 input distances. Sequential sums, then the two largest *cells*, including ties."""
    check(isinstance(d, np.ndarray) and d.dtype == np.float32 and d.ndim in (2, 3)
          and d.shape[-2:] == (4, 576) and keep in KEEP.values(), "distance shape or layer set")
    t = d[..., 0, :].astype(np.float32 if single else np.float64)
    for j in keep:
        x = d[..., j, :]
        check(np.isfinite(x).all() and 0 <= x.min() <= x.max() <= 2, "invalid distance")
        if j:
            t += x
    top = np.partition(t, -2, axis=-1)
    return top[..., -1] + top[..., -2]


def boundaries(f64, f32, cut):
    """Always promote the FP32 result explicitly before comparing to a 64-bit scalar."""
    a = np.asarray(f64, dtype=np.float64)
    b = np.asarray(f32, dtype=np.float64)
    c = float(cut)
    rounded = float(np.float32(c))
    check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
          and np.isfinite(c) and np.isfinite(rounded), "invalid boundary comparison")
    return dict(main=a >= c, query32=b >= c, cut32=a >= rounded, both32=b >= rounded)


def observe(stats, f64, f32, cut, reference):
    """Update per-gate diagnostics once per image, shared by the two high actions."""
    flags = boundaries(f64, f32, cut)
    actual = flags["main"]
    a = np.asarray(f64, dtype=np.float64)
    b = np.asarray(f32, dtype=np.float64)
    ref = np.asarray(reference, dtype=bool)
    check(ref.shape == actual.shape, "reference shape")
    stats["n"] += int(a.size)
    stats["high"] += int(actual.sum())
    stats["up_from_all"] += int((actual & ~ref).sum())
    stats["down_from_all"] += int((~actual & ref).sum())
    stats["equal_cut"] += int((a == cut).sum())
    stats["equal_both32"] += int((b == float(np.float32(cut))).sum())
    for key in ("query32", "cut32", "both32"):
        stats[key+"_up"] += int((flags[key] & ~actual).sum())
        stats[key+"_down"] += int((~flags[key] & actual).sum())
    stats["max_abs_rounding"] = max(stats["max_abs_rounding"], float(np.abs(a-b).max()))
    margin = float(np.abs(a-cut).min())
    stats["min_abs_margin"] = min(stats.get("min_abs_margin", margin), margin)
    return actual


def learn(normal):
    check(normal.ndim == 3 and len(normal) in (12, 32), "unexpected support count")
    result = {}
    for name, keep in KEEP.items():
        f = peaks(normal, keep)
        loc = float(np.median(f))
        mad = float(np.median(np.abs(f-loc)))
        check(mad > 0, "zero two-peak MAD")
        cut = loc + g.old.RISK_THRESHOLD*g.old.MAD_TO_SD*mad
        if name == "all":
            reference = f >= cut
        stats = Counter()
        observe(stats, f, peaks(normal, keep, single=True), cut, reference)
        result[name] = dict(layers=[af.CHANNELS[i] for i in keep], median=loc, mad=mad, cut=cut,
                            cut32=float(np.float32(cut)), loo_sha=g.sha_array(normal[:, keep]),
                            roles={"support":stats, "A":Counter(), "calibration":Counter()})
    return result


def prepare(evidence):
    cert = st.R/"bank/certified.json"
    d09 = st.get(st.path_for("D09", "out/summary.json"))
    check(st.sha(cert) == d09["certificate"], "bank receipt drift")
    hashes = st.get(cert)["products"]
    prior = st.get(st.path_for("G60", "out/fits.json"))
    fits = {}
    for key, group in grouped(rows(["support"])).items():
        st.check_stop()
        root = st.R/"bank"/key
        d, p = d09["products"][key], prior[key]
        check(st.sha(root/"normal.npy") == d["normal"] == hashes[key] == p["source"]
              and st.sha(root/"verified.json") == d["source"], "support LOO drift")
        bank = st.get(root/"verified.json")
        check(bank["revision"] == g.MODEL and bank["product"] == key
              and len(group) == d["n"] == p["n"] and st.digest([v["id"] for v in group]) == p["ids"],
              "support roster")
        for i, (rec, src) in enumerate(zip(group, bank["refs"], strict=True)):
            row = evidence.index[rec["id"]]
            check(rec["id"] == src["id"] == row["id"] and row["role"] == "support"
                  and rec["sha256"] == src["image"] == row["image"] and src["visual_hash"] == row["visual"]
                  and row["key"] == key and row["support_index"] == i, "support identity")
        normal = np.load(root/"normal.npy", allow_pickle=False)
        check(len(normal) == len(group), "wrong LOO size")
        gates = learn(normal)
        old = p["arms"]["r60_uen"]
        check(all(old[k] == 8*gates["all"][k] for k in ("median", "mad", "cut"))
              and gates["all"]["roles"]["support"]["high"] == old["support_high"]
              and np.array_equal(8*peaks(normal, KEEP["all"]), af.pools(normal, p["ratio"])["r60_uen"]),
              "G60 support gate drift")
        fits[key] = dict(n=len(group), source=p["source"], ids=p["ids"], gates=gates)
    check(set(fits) == set(prior) == set(hashes) == set(d09["products"])
          and len(fits) == 27 and sum(v["n"] for v in fits.values()) == 844, "product coverage")
    return fits


def _action(row, flag, suffix, original, trajectory, signature):
    action = HIGH[suffix] if flag else bi.LOW
    src = (trajectory if action == jd.JOINT else original)[action]
    check(row["branch"] == ("H" if flag else "L") and row["action"] == action
          and row["maps_sha"] == signature and row["x"] is None
          and all(row[k] == src[k] for k in bi.SOURCE), "action or source mismatch")


def validate(rec, original, binary, trajectory, cuts, affine, signature):
    gates = {b: binary[f"b6_{b}_bin"] for b in sw.GATES}
    tuple(sw.derive(rec, original, gates))
    owners, by_set = {}, {}
    for block in (original, trajectory):
        for arm, row in block.items():
            check((row["id"], row["role"], row["sha256"], row["arm"]) ==
                  (rec["id"], rec["role"], rec["sha256"], arm)
                  and all(row[k] == original[jd.BASE][k] for k in g.SIGNATURE), "source signature")
            if arm == "Full":
                continue
            key = tuple(row["selected"])
            evidence = tuple(row[k] for k in g.READOUT if k != "selected")
            check(by_set.setdefault(key, evidence) == evidence, "same-set readout drift")
            owner = owners.setdefault(key, (block is original, arm))
            prefix = "@R01/" if owner[0] and block is trajectory else ""
            check(row["readout_arm"] == prefix+owner[1], "readout source")
    base = jd.Selection.parse(rec, original[jd.BASE])
    sources = {a:jd.fingerprint(v) for a,v in original.items() if v["readout_arm"] == a}
    jd.diagnose(rec, base, trajectory, sources, original[g.MERGER]["maps_sha"])
    for suffix, old, new in (("ub", gates["p"], affine["r60_rpb"]),
                             ("j", cuts["c18_p_j"], affine["r60_rpn"])):
        flag = new["signals"]["pool"] >= new["signals"]["cut"]
        _action(new, flag, "ub", original, trajectory, signature)
        _action(old, flag, suffix, original, trajectory, signature)
        signal = old["signals"]["PKB0131" if suffix == "ub" else "gate_value"]
        check(np.isfinite(signal) and flag == (signal >= g.old.RISK_THRESHOLD), "parent threshold")
    check(cuts["c18_p_j"]["gate_arm"] == "e17_p_no_mean", "wrong J gate")


def derive(rec, full, gates, original, binary, trajectory, cuts, affine):
    sig = g.sha_array(full)
    validate(rec, original, binary, trajectory, cuts, affine, sig)
    for drop, keep in KEEP.items():
        fit = gates[drop]
        value = float(peaks(full, keep))
        if drop == "all":
            reference = value >= fit["cut"]
        flag = bool(observe(fit["roles"][rec["role"]], value, peaks(full, keep, single=True),
                            fit["cut"], reference))
        signature = g.sha_array(full[list(keep)])
        for suffix, high in HIGH.items():
            action = high if flag else bi.LOW
            src = (trajectory if action == jd.JOINT else original)[action]
            name = f"r64_{drop}_{suffix}"
            signals = dict(pool=value, cut=fit["cut"])
            row = bi.copy_action(src, name, flag, action, signals)
            row["maps_sha"] = signature
            if name == "r64_all_ub":
                expected = dict(row, arm="r60_uen", signals=dict(pool=8*value, cut=8*fit["cut"]))
                check(expected == affine["r60_uen"], "G60 r60_uen row mismatch")
            owner = "R12" if action == jd.JOINT else "R01"
            row.update(action_source=owner,
                       readout_source="R01" if row["readout_arm"].startswith("@R01/") else owner)
            yield row


def registry(state):
    check(state["config"] == config() and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "G64 design")
    samples = {r: st.sha(st.manifest(r)) for r in config()["samples"]}
    query = {r:samples[r] for r in ("A", "calibration")}
    runs = {tag: st.info(tag) for tag in PARENTS}
    check(state["samples"] == samples and state["parents"] == [v[0].name for v in runs.values()]
          and state["receipts"] == {k:v[2]["receipt"] for k,v in runs.items()}, "source lineage")
    specs = {}
    for tag, (_, f, _, files) in runs.items():
        cfg = f["config"]
        roles = samples if tag in ("G60", "Q09") else {"support":samples["support"]} if tag == "D09" else query
        check(f["samples"] == roles and cfg["name"] == tag, "parent role or ID")
        for k, h in f.get("receipts", {}).items():
            if k in runs:
                check(h == state["receipts"][k], "parent lineage drift")
        if tag not in PRED:
            continue
        if tag in ("R01", "R12"):
            check(cfg["model"] == g.MODEL and cfg["size"] == 672 and cfg["k"] == 192
                  and cfg["backend"] == "sdpa" and cfg["dtype"] == "BF16" and not cfg["tf32"]
                  and cfg["readout"] == "all; FP32 log_softmax Yes 9454 - No 2753"
                  and not cfg["audit"], "physical protocol")
            arms = cfg["arms"]
            if tag == "R01":
                check(cfg["write_cache"] and not cfg["cache_run"], "missing original cache")
            else:
                check(arms == list(jd.ARMS) and cfg["extension"] == "joint_router" and cfg["check_arms"]
                      and cfg["cache_run"] == cfg["reuse_index"]["source"] == runs["R01"][0].name, "wrong R12")
        else:
            arms = st.get(st.path_for(tag, "out/summary.json"))["arms"]
            expected = {"G06":list(ld.sg.bg.ARMS), "G18":list(ld.cuts.ARMS), "G60":af.ARMS}
            parents = {"G06":["R01"], "G18":ld.cuts.PARENTS, "G60":af.PARENTS}
            check(arms == expected[tag] and cfg["parents"] == parents[tag] and
                  set(f["receipts"]) == set(parents[tag]), "wrong replay ancestry or arms")
        check(files and all(Path(p).name == "predictions.jsonl" for p in files), "missing predictions")
        specs[tag] = (files, arms)
    check(runs["G18"][1]["receipts"]["G17"] == runs["G60"][1]["receipts"]["G17"], "different G17")
    root = runs["R01"][0]
    proof = st.get(root/"review.json")["details"]["cache_index"]
    check(st.sha(root/"cache_index.json") == proof and runs["Q09"][1]["config"]["prompt_source"] == root.name,
          "Q09 cache binding")
    ids = paired.manifests(st.manifest("A"), st.manifest("calibration"))
    index = st.get(root/"cache_index.json")
    check(set(ids) == set(index), "query IDs")
    return ids, specs, index, proof


def aligned(ids, specs):
    original, binary, trajectory, cuts, affine = (ld.stream(specs[k], ids) for k in PRED)
    seen = set()
    for (sid, *blocks), (other, old) in zip(ld.dm.align(original, binary, trajectory, cuts), affine, strict=True):
        check(sid == other and sid not in seen, "misaligned or duplicate ID")
        seen.add(sid)
        yield ids[sid], (*blocks, old)
    check(seen == ids.keys(), "missing predictions")


def overview(archive):
    table = {}
    for drop in KEEP:
        roles = table[drop] = {}
        for role, n in (("support",844), ("A",2381), ("calibration",9840)):
            items = [v["gates"][drop]["roles"][role] for v in archive.values()]
            total = Counter()
            for row in items:
                total.update(row)
            check(total["n"] == n, "incomplete precision audit")
            if drop != "all":
                check(total["high"] == table["all"][role]["high"] + total["up_from_all"] -
                      total["down_from_all"], "unbalanced gate transitions")
            total["min_abs_margin"] = min(v["min_abs_margin"] for v in items)
            total["max_abs_rounding"] = max(v["max_abs_rounding"] for v in items)
            roles[role] = total
    return table


def main(path):
    state = st.get(path)
    ids, specs, index, proof = registry(state)
    out = path.parent/"out"
    with maps.Evidence("Q09") as source, bi.Replay(out, ARMS) as replay:
        archive = prepare(source)
        for i, (rec, group) in enumerate(aligned(ids, specs)):
            if i % 500 == 0:
                st.check_stop()
                print(i, flush=True)
            item = archive[product(rec)]
            full = ld.query_maps(source, rec, index[rec["id"]], group[0][g.P61], item["n"])
            replay.emit(rec, derive(rec, full, item["gates"], *group))
    diagnostics = overview(archive)
    paired.write(out/"fits.json", archive)
    replay.finish(state, gates=diagnostics, cache_index=proof, new_forwards=0,
                  uen_checks=len(ids), support_queries=844, threshold=g.old.RISK_THRESHOLD,
                  mad_to_sd=g.old.MAD_TO_SD, precision_modes=["main","query32","cut32","both32"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))

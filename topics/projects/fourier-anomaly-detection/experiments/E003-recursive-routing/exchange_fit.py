"""G38. Exchange the complete support fit and query search, then change the high action."""
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np

import binary_inputs as bi
import dual_memory as dm
import gate_replay as g
import layer_drop as ld
import map_store as maps
from paired import check, label, write
import position_contrast as pc
import row_gate as rg
import row_verify as rv
from runio import product, rows
import study as st
from tables import output


MODES = tuple(rg.SPECS["G22"])
CROSS = (("full", "typical"), ("typical", "full"), ("whole", "typical"), ("typical", "whole"))
MOTHERS = dict(pc.MOTHERS)
SAMPLES = list(pc.SAMPLES)
EXTRA = {"G15": list(dm.ARMS), "G17": ld.sg.ARMS, "G18": list(ld.cuts.ARMS), "G22": rg.names("G22")}
SUPPORT = ("D09", "Q09", "D22", "Q22")
PRED = [*dm.PARENTS, *EXTRA]
PARENTS = [*PRED, *SUPPORT]
OUTPUTS = [*ld.OUTPUTS, "dispatch.csv"]
CODE = [*pc.CODE, "exchange_fit.py", "test_exchange_fit.py", "EXCHANGE_FIT.md",
        "row_gate.py", "row_verify.py", "row_memory.py", "row_subset.py",
        "spatial_mean.py", "tables.py"]


def arm(query, fit, high="ub"):
    """First coordinate selects the actual search. Second selects the entire normal fit."""
    check(high in MOTHERS, "high action")
    if query == fit:
        if query == "full":
            return MOTHERS[high]
        check(query in MODES, "unknown row mode")
        return rg.named("G22", query, "no_mean") if high == "ub" else f"r38_{query}_j"
    check(high == "ub" and (query, fit) in CROSS, "undeclared exchange")
    return f"r38_q{query}_f{fit}"


SPECS = {arm(q, f): (q, f, "ub") for q, f in CROSS}
SPECS.update({arm(m, m, "j"): (m, m, "j") for m in MODES})
ARMS = list(SPECS)


def comparisons(name):
    q, f, h = SPECS[name]
    # Deduplicate the full diagonal when one of the coordinates is already full.
    return tuple(dict.fromkeys((MOTHERS[h], arm(q, q), arm(f, f))))


def registry(state):
    cfg = state["config"]
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and cfg["name"] == "G38"
          and cfg["kind"] == "replay" and cfg["program"] == "exchange_fit.py"
          and cfg["pred"] == PRED and cfg["parents"] == PARENTS and cfg["arms"] == ARMS
          and cfg["samples"] == SAMPLES and sorted(cfg["outputs"]) == sorted(OUTPUTS), "G38 design")
    samples = state["samples"]
    check(samples == {r: st.sha(st.manifest(r)) for r in SAMPLES}, "manifest drift")
    query = {r: samples[r] for r in ("A", "calibration")}
    reg = {tag: st.info(tag) for tag in (*EXTRA, *SUPPORT)}
    base = reg["G15"][1]
    ids, specs = dm.registry(base)
    check(base["samples"] == query and state["parents"] == base["parents"] + [r[0].name for r in reg.values()]
          and state["receipts"] == {**base["receipts"], **{k: r[2]["receipt"] for k, r in reg.items()}},
          "wrong parent run or receipt")
    for tag, (_, frozen, _, files) in reg.items():
        want = (query if tag in ("G15", "G18") else
                {"support": samples["support"]} if tag in ("D09", "D22") else samples)
        check(frozen["config"]["name"] == tag and frozen["samples"] == want, "parent sample mismatch")
        for t, receipt in frozen.get("receipts", {}).items():
            if t in PARENTS:
                check(receipt == state["receipts"][t], "parent receipt mismatch")
        if tag in EXTRA:
            arms = st.get(st.path_for(tag, "out/summary.json"))["arms"]
            check(files and arms == EXTRA[tag], "prediction arms")
            specs[tag] = files, arms
    old = reg["G22"][1]["config"]
    check(reg["G17"][1]["config"]["parents"] == ld.sg.PARENTS
          and reg["G18"][1]["config"]["parents"] == ld.cuts.PARENTS
          and old["program"] == "row_gate.py" and old["maps"] == "Q22"
          and old["parents"] == ["R01", "G06", "G17", "Q09", "D09", "D22", "Q22"], "gate lineage")
    frozen = reg["Q22"][1]
    q22 = frozen["config"]
    root = st.TASKS / base["parents"][0]
    check(q22["maps"] == "Q09" and q22["map_pool"] == "full" and not q22["audit"]
          and q22["arms"] == list(rv.ALL) and q22["focus"] == "row_subset"
          and q22["prompt_source"] == reg["Q09"][1]["config"]["prompt_source"] == root.name,
          "Q22 cache source")
    for tag in ("D09", "D22"):
        check(frozen["cpu"][tag] == dict(run_id=reg[tag][0].name, receipt=state["receipts"][tag]),
              "Q22 support provenance")
    path = st.path_for("D22", "out/summary.json")
    book = st.get(path)
    check(book["methods"] == list(MODES) and path.parent == st.R / q22["row_directory"]
          and st.sha(path) == frozen["assets"][str(path)], "D22 row catalog")
    for key, spec in book["products"].items():
        positions = st.path_for("D22", f"out/{key}.npy")
        check(st.sha(positions) == spec["sha256"] == frozen["assets"][str(positions)], "D22 positions")
    index = root / "cache_index.json"
    stamp = st.get(root / "review.json")["details"]["cache_index"]
    check(st.sha(index) == stamp, "R01 cache index")
    prompts = st.get(index)
    check(prompts.keys() == ids.keys(), "R01 prompt IDs")
    return ids, specs, prompts, stamp, book["products"]


def aligned(ids, specs):
    streams = {t: ld.stream(specs[t], ids) for t in PRED}
    physical = dm.align(*(streams[t] for t in dm.PARENTS))
    seen = set()
    for (sid, *groups), *rest in zip(physical, *(streams[t] for t in EXTRA), strict=True):
        check(sid not in seen and all(i == sid for i, _ in rest), "source ID alignment")
        seen.add(sid)
        yield ids[sid], (*groups, *(group for _, group in rest))
    check(seen == ids.keys(), "query coverage")


def checked_row(item, q09, q22, stats):
    sid = item["id"]
    x = q22.read(item)
    rv.check_row(item, q22.index[sid], q09.index[sid], x, stats, audit=False)
    return x


def prepare(q09, q22, book):
    parent, _ = ld.prepare(q09)
    # Verify support row metadata even though row_gate.prepare also checks the byte hashes.
    for item in rows(["support"]):
        checked_row(item, q09, q22, book[product(item)])
    models, report = rg.prepare("G22", q22)
    check(parent.keys() == book.keys() == models.keys()
          and report == st.get(st.path_for("G22", "out/fits.json")), "G22 fit drift")
    for key, values in models.items():
        old = parent[key][1]["p"]
        for left, right in ((old[0]["layers"], values["full"][0]["layers"]),
                            (old[1]["no_mean"]["mad"], values["full"][1]["no_mean"]["mad"])):
            check(all(np.array_equal(a, b) for a, b in zip(left, right, strict=True)), "full fit drift")
    return parent, models, report


def inputs(item, q09, q22, stats, entry, baseline):
    """Read Q09 maxima once. Only Q22 physical rows may supply reduced query fields."""
    sid = item["id"]
    meta = q09.index[sid]
    signature = {k: baseline[k] for k in g.SIGNATURE}
    check(meta["id"] == entry["id"] == sid and entry["image"] == item["sha256"]
          and signature == entry["signature"] and meta["signature"] == st.digest(signature)
          and meta["visual"] == baseline["visual_hash"] and meta["cached"] == entry["file"]
          and meta["n"] == stats["n"] and meta["support_index"] is None, "query signature")
    sim = q09.read(item, full=True)["maxima"]
    full = maps.expand(sim)
    check(meta["maps"] == g.sha_array(full) == baseline["maps_sha"], "Q09 full fields")
    raw = checked_row(item, q09, q22, stats)
    data = {"full": full, **{m: rv.four(raw, m) for m in MODES}}
    drift = rv.compare(data["whole"], maps.middle_only(sim, stats["whole"]))
    return data, drift


def verify(item, data, parent, fits, blocks):
    """Rebuild both original gates and every G22 row, including the old PKB controls."""
    original, binary = blocks[:2]
    mothers = pc.verify(item, data["full"], parent, blocks)
    g22 = blocks[-1]
    for m in ("full", *MODES):
        x = data[m]
        check(np.array_equal(x[0], data["full"][0]), "merger moved")
        for key, (flag, value) in rg.score(x, fits[m]).items():
            if m == "full":
                a = rg.BGS[key]
                old = binary[a] if key == "pkb" else mothers[a]
            else:
                a = rg.named("G22", m, key)
                old = g22[a]
            row = rg.decision(flag, value, a, key, x, original)
            check(all(old[k] == row[k] for k in row) and (m == "full" or row == old),
                  "diagonal prediction drift")
    return {**mothers, **g22}


def decisions(data, fits):
    """No score, task label or prior branch is available at this boundary."""
    for name, (q, f, h) in SPECS.items():
        x, model = data[q], fits[f]
        high, signals = ld.decide(x, model)["nom"]
        check((high, signals["gate_value"]) == rg.score(x, model)["no_mean"], "no_mean arithmetic")
        yield name, high, signals, g.sha_array(x), ld.HIGH[h] if high else bi.LOW


def derive(item, data, parent, fits, blocks, totals):
    controls = verify(item, data, parent, fits, blocks)
    original, trajectory = blocks[0], blocks[2]
    for name, high, signals, stamp, action in decisions(data, fits):
        q, f, h = SPECS[name]
        base = controls[MOTHERS[h]]
        same_query = controls[arm(q, q)]
        check(stamp == same_query["maps_sha"], "wrong search source")
        owner = "R12" if action == dm.jd.JOINT else "R01"
        source = (trajectory if owner == "R12" else original)[action]
        row = bi.copy_action(source, name, high, action, signals)
        row.update(maps_sha=stamp, query_mode=q, fit_mode=f, parent_arm=MOTHERS[h],
                   parent_branch=base["branch"], action_source=owner,
                   readout_source="R01" if source["readout_arm"].startswith("@R01/") else owner)
        if h == "j":
            check(row["branch"] == same_query["branch"] and signals == same_query["signals"],
                  "action change altered the gate")
        for ref in comparisons(name):
            old = controls[ref]
            was = old["branch"] == "H"
            if action == old["action"]:
                check(all(row[k] == old[k] for k in bi.SOURCE), "same action, different evidence")
            key = item["dataset"], item["product"], item["role"], label(item), name, ref
            totals[key].update(images=1, original_high=int(was), high=int(high), changed=int(high != was),
                               to_high=int(high and not was), to_low=int(was and not high))
        yield row


def dispatch(totals, n):
    pairs = Counter()
    for key, v in sorted(totals.items()):
        name, ref = key[-2:]
        check(v["changed"] == v["to_high"] + v["to_low"]
              and v["high"] - v["original_high"] == v["to_high"] - v["to_low"], "transition counts")
        pairs[name, ref] += v["images"]
        yield dict(zip(("dataset", "product", "role", "size", "arm", "parent"), key, strict=True),
                   **v)
    check(pairs == {(a, p): n for a in ARMS for p in comparisons(a)}, "incomplete comparisons")


def main(path):
    state = st.get(path)
    ids, specs, prompts, stamp, book = registry(state)
    out = path.parent / "out"
    totals = defaultdict(Counter)
    changes, maximum = 0, 0.
    with maps.Evidence("Q09") as q09, rv.RowEvidence("Q22") as q22, bi.Replay(out, ARMS) as replay:
        parents, fits, report = prepare(q09, q22, book)
        write(out / "fits.json", report)
        for i, (item, blocks) in enumerate(aligned(ids, specs)):
            if i % 500 == 0:
                st.check_stop()
                print(i, flush=True)
            key = product(item)
            data, (changed, gap) = inputs(item, q09, q22, book[key], prompts[item["id"]], blocks[0][g.P61])
            changes += changed
            maximum = max(maximum, gap)
            replay.emit(item, derive(item, data, parents[key], fits[key], blocks, totals))
    output(out, "dispatch", dispatch(totals, len(ids)))
    replay.finish(state, cache_index=stamp, mothers=MOTHERS, specs=SPECS, maps=["Q09", "Q22"],
                  comparisons={a: comparisons(a) for a in ARMS}, threshold=g.old.RISK_THRESHOLD,
                  witness_changed=changes, witness_max_abs=maximum, g22_checks=len(ids)*len(EXTRA["G22"]),
                  original_checks=len(ids)*len(MOTHERS), new_forwards=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

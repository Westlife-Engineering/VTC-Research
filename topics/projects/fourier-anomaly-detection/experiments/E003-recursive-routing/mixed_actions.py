"""G21. Mix already executed full and small actions within an identical binary gate."""
from collections import Counter
import math
import os
from pathlib import Path
import sys

import binary_gate as bg
import binary_inputs as bi
import paired
from paired import check
import study as st
import switches as sw

PARENTS = ["G06", "G14"]
OUTPUTS = ["predictions.jsonl", "summary.json", "audit.json"]
CAPS = (8, 16)
ORIGINAL = "b6_p_bin"
PAIRS = {(c, gate): ((ORIGINAL, f"r14_r{c}_ofs") if gate == "orig"
                    else (f"r14_r{c}_ssf", f"r14_r{c}_sss"))
         for c in CAPS for gate in ("orig", "small")}
ARMS = [f"r21_r{c}_{gate}_{small}" for c, gate in PAIRS for small in ("l", "h")]
G14_ARMS = [f"r14_r{c}_{code}" for c in CAPS for code in ("fff", "sfs", "ssf", "ofs", "sss")]
GATE = ("branch", "signals", "maps_sha", "action", "x", "steps")


def registry(state):
    cfg = state["config"]
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU replay only")
    check(cfg["name"] == "G21" and cfg["program"] == "mixed_actions.py"
          and cfg["kind"] == "replay" and cfg["parents"] == cfg["pred"] == PARENTS
          and cfg["arms"] == ARMS and cfg["samples"] == ["A", "calibration"]
          and sorted(cfg["outputs"]) == sorted(OUTPUTS), "G21 configuration")
    paths = [st.manifest(k) for k in cfg["samples"]]
    check(state["samples"] == {p.stem: st.sha(p) for p in paths}, "manifest hash")
    ids = paired.manifests(*paths)
    roots, receipts, readers = [], {}, []
    for tag in PARENTS:
        st.check_stop()
        root, frozen, status, files = st.info(tag)
        src = frozen["config"]
        check(src["name"] == tag and src["kind"] == "replay"
              and files == [str(root/"out/predictions.jsonl")], "parent prediction source")
        summary = st.get(st.path_for(tag, "out/summary.json"))
        arms = summary["arms"]
        check(summary["images"] == len(ids) and len(arms) == len(set(arms)), "parent coverage")
        if tag == "G06":
            check(src["program"] == "binary_gate.py" and src["parents"] == src["pred"] == ["R01"]
                  and set(arms) == set(bg.ARMS) and frozen["samples"] == state["samples"]
                  and set(frozen["receipts"]) == {"R01"}, "wrong G06")
            r01 = frozen["parents"][0], frozen["receipts"]["R01"]
        else:
            check(src["program"] == "compact_cross.py" and src["pred"] == ["R01", "G06"]
                  and src["parents"] == ["R01", "G06", "D01", "D09", "Q09", "G09", "R14"]
                  and arms == src["arms"] == G14_ARMS and set(frozen["samples"]) == {"support", *state["samples"]}
                  and all(frozen["samples"][k] == v for k, v in state["samples"].items()), "wrong G14")
            check((frozen["parents"][0], frozen["receipts"]["R01"]) == r01
                  and frozen["parents"][1] == roots[0] and frozen["receipts"]["G06"] == receipts["G06"],
                  "G14 used a different R01 or G06")
        roots.append(root.name)
        receipts[tag] = status["receipt"]
        readers.append(sw.blocks(files, arms))
    check(state["parents"] == roots and state["receipts"] == receipts, "G21 parent receipts")
    return ids, readers


def validate(item, binary, compact):
    """Check all source rows before emitting a single mixed row for the image."""
    anchor = binary[ORIGINAL]
    check(item["role"] in ("A", "calibration") and anchor["grid"] == [24, 24]
          and anchor["n"] == 576 and anchor["text_rows"] == 37, "query geometry or split")
    outputs, actions = {}, {}
    for arm in (ORIGINAL, *G14_ARMS):
        row = anchor if arm == ORIGINAL else compact[arm]
        check((row["arm"], row["id"], row["role"], row["sha256"]) ==
              (arm, item["id"], item["role"], item["sha256"])
              and all(row[k] == anchor[k] for k in sw.INPUT) and row["defect"] == anchor["defect"],
              f"image or prompt drift {arm}")
        signals = row["signals"]
        risk = signals["PKB0131"]
        high = risk >= sw.old.RISK_THRESHOLD
        method = bi.HIGH if high else bi.LOW
        check(set(signals) == {"PKB0131"} and math.isfinite(risk)
              and row["branch"] == ("H" if high else "L") and row["action"] == method
              and row["x"] is None and row["steps"] == row["k"] == 192, f"binary gate drift {arm}")
        check(row["score"] == row["yes"] - row["no"] and math.isfinite(row["score"])
              and isinstance(row["readout_arm"], str) and row["readout_arm"], f"readout drift {arm}")
        sel = row["selected"]
        check(len(sel) == len(row["order"]) == 192 and sel == sorted(set(row["order"]))
              and all(type(j) is int for j in row["order"]) and 0 <= sel[0] <= sel[-1] < 576,
              f"invalid selection {arm}")
        evidence = tuple(row[k] for k in sw.READOUT)
        check(outputs.setdefault(tuple(sel), evidence) == evidence, "same input set, different readout")
        if arm == ORIGINAL:
            name = method
        else:
            cap, code = arm.split("_")[1:]
            name = method if code.endswith("f") else f"a14_{cap}_{row['branch'].lower()}"
            check(row["source_arm"] == name, f"action source drift {arm}")
        values = tuple(row[k] for k in bi.SOURCE)
        check(actions.setdefault(name, values) == values, "same physical action, different evidence")
    for full, small in PAIRS.values():
        ref = anchor if full == ORIGINAL else compact[full]
        check(all(ref[k] == compact[small][k] for k in GATE), f"gate mismatch {full}/{small}")


def derive(item, binary, compact):
    validate(item, binary, compact)
    for (cap, gate), (full, small) in PAIRS.items():
        ref = binary[full] if full == ORIGINAL else compact[full]
        branch = ref["branch"]
        for side in ("l", "h"):
            use_small = branch == side.upper()
            row = compact[small] if use_small else ref
            arm = f"r21_r{cap}_{gate}_{side}"
            source = "R14" if use_small else "R01"
            result = {k: row[k] for k in bi.SOURCE}
            result.update({k: ref[k] for k in GATE})
            result.update(arm=arm, gate_arm=full, parent_arm=row["arm"],
                          source_arm=row.get("source_arm", row["action"]), action_source=source,
                          readout_source="R01" if row["readout_arm"].startswith("@R01/") else source)
            yield result


def main(path):
    state = st.get(path)
    ids, readers = registry(state)
    counts = Counter()
    with bi.Replay(path.parent/"out", ARMS) as replay:
        for i, ((sid, binary), (other, compact)) in enumerate(zip(*readers, strict=True), 1):
            check(sid == other and sid in ids, "misaligned G06/G14 streams")
            rows = list(derive(ids[sid], binary, compact))
            replay.emit(ids[sid], rows)
            for row in rows:
                counts[row["arm"], row["parent_arm"], row["action_source"], row["readout_source"]] += 1
            if i % 500 == 0:
                st.check_stop()
    check(replay.seen == set(ids), "incomplete replay")
    origins = [dict(arm=a, parent_arm=p, action_source=s, readout_source=r, n=n)
               for (a, p, s, r), n in sorted(counts.items())]
    replay.finish(state, checked_pairs=len(ids)*len(PAIRS), origins=origins, new_forwards=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""G15. Replay two greedy trajectories under the registered p/s gates on A and calibration."""
from __future__ import annotations

from collections import Counter
import math
import os
from pathlib import Path
import sys

import binary_gate as bg
import binary_inputs as bi
import joint_diagnostics as jd
import low_action as g11
import paired
from paired import check
import study as st
import switches as sw

PARENTS = ["R01", "G06", "R12", "G11"]
CODE = ["binary_gate.py", "binary_inputs.py", "gate_replay.py", "switches.py",
        "joint_diagnostics.py", "low_action.py", "match_gate.py", "paired.py",
        "test_dual_memory.py", "test_joint_diagnostics.py", "DUAL_MEMORY.md"]
OUTPUTS = ["predictions.jsonl", "summary.json", "audit.json"]
ACTIONS = {"d": jd.DIVERSE, "j": jd.JOINT, "a": jd.BASE, "ub": bi.HIGH, "lf": bi.LOW}
PAIRS = (("d", "j"), ("j", "d"), ("d", "a"), ("d", "ub"), ("lf", "j"))
ARMS = {f"m15_{b}_{l}_{h}": (b, ACTIONS[l], ACTIONS[h])
        for b in ("p", "s") for l, h in PAIRS}


def dispatch(flags):
    """The selector sees only two gate bits."""
    check(set(flags) == {"p", "s"} and all(type(v) is bool for v in flags.values()), "gate bits")
    for name, (b, lo, hi) in ARMS.items():
        yield name, b, flags[b], hi if flags[b] else lo


def registry(state):
    cfg = state["config"]
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU replay only")
    check(cfg["name"] == "G15" and cfg["kind"] == "replay" and cfg["program"] == "dual_memory.py"
          and cfg["parents"] == cfg["pred"] == PARENTS and cfg["arms"] == list(ARMS)
          and cfg["samples"] == ["A", "calibration"] and sorted(cfg["outputs"]) == sorted(OUTPUTS),
          "G15 design drift")
    samples = [st.manifest(k) for k in cfg["samples"]]
    check(state["samples"] == {p.stem: st.sha(p) for p in samples}, "sample drift")
    ids = paired.manifests(*samples)
    roots, receipts, specs = [], {}, {}
    for tag in PARENTS:
        st.check_stop()
        root, frozen, run, files = st.info(tag)
        roots.append(root.name)
        receipts[tag] = run["receipt"]
        src = frozen["config"]
        check(src["name"] == tag and frozen["samples"] == state["samples"] and files
              and all(Path(p).name == "predictions.jsonl" for p in files), "source or roles")
        if tag in ("R01", "R12"):
            check(src["model"] == jd.m.MODEL and src["size"] == 672 and src["k"] == 192
                  and src["backend"] == "sdpa" and src["dtype"] == "BF16" and not src["tf32"]
                  and src["readout"] == "all; FP32 log_softmax Yes 9454 - No 2753"
                  and not src["audit"], "incompatible physical source")
            arms = src["arms"]
            if tag == "R01":
                check(src["write_cache"] and not src["cache_run"] and
                      {bi.LOW, bi.HIGH, jd.BASE, sw.MERGER, sw.P61, "ag", "fg", "ff", "uniform"}
                      <= set(arms), "wrong R01")
            else:
                check(src["extension"] == "joint_router" and src["check_arms"]
                      and src["cache_run"] == src["reuse_index"]["source"] == roots[0]
                      and arms == list(jd.ARMS), "wrong R12")
        else:
            arms = st.get(st.path_for(tag, "out/summary.json"))["arms"]
            expected = ["R01"] if tag == "G06" else ["R01", "G06", "G07"]
            check(src["kind"] == "replay" and src["pred"] == src["parents"] == expected
                  and set(frozen["receipts"]) == set(expected)
                  and all(frozen["receipts"][t] == receipts[t] and frozen["parents"][i] == roots[i]
                          for i, t in enumerate(expected) if t != "G07"), "gate lineage")
            if tag == "G06":
                check(src["program"] == "binary_gate.py" and set(arms) == set(bg.ARMS), "wrong G06")
            else:
                check(src["program"] == "low_action.py" and arms == src["arms"] == list(g11.ARMS),
                      "wrong G11")
        check(len(set(arms)) == len(arms), "duplicate arm")
        specs[tag] = (files, arms)
    check(state["parents"] == roots and state["receipts"] == receipts, "parent or receipt drift")
    return ids, specs


def align(r01, g06, r12, low):
    """G06 and G11 follow R01 order. R12 can have a different shard assignment."""
    pending = {}
    for original, binary, anchors in zip(r01, g06, low, strict=True):
        sid = original[0]
        check(sid == binary[0] == anchors[0], "replay order")
        while sid not in pending:
            item = next(r12, None)
            check(item is not None and item[0] not in pending, "missing or repeated R12 block")
            pending[item[0]] = item[1]
        yield sid, original[1], binary[1], pending.pop(sid), anchors[1]
    check(not pending and next(r12, None) is None, "extra R12 rows")


def validate(rec, original, binary, trajectories, anchors):
    """Validate whole-image sources before deriving either background."""
    check(rec["role"] in ("A", "calibration") and (rec["role"] == "A" or rec["label"] == 0),
          "invalid role")
    common, primary = {}, {}
    for block in (original, binary, trajectories, anchors):
        for arm, row in block.items():
            check((row["id"], row["role"], row["sha256"], row["arm"]) ==
                  (rec["id"], rec["role"], rec["sha256"], arm), "row identity")
            check(all(row[k] == original[jd.BASE][k] for k in sw.SIGNATURE), "prompt drift")
            if arm == "Full":
                continue
            key = tuple(row["selected"])
            out = tuple(row[k] for k in sw.READOUT if k != "selected")
            check(common.setdefault(key, out) == out, "same-set evidence drift")
            if block is original:
                check(row["readout_arm"] == primary.setdefault(key, arm), "R01 readout owner")
    primary = {key: "@R01/" + name for key, name in primary.items()}
    for arm in jd.ARMS:
        row = trajectories[arm]
        check(row["readout_arm"] == primary.setdefault(tuple(row["selected"]), arm),
              "R12 readout owner")
    gates = {b: binary[f"b6_{b}_bin"] for b in sw.GATES}
    # Exhaust the generator to check both original parent paths and all four binary gates.
    tuple(sw.derive(rec, original, gates))
    for b, gate in gates.items():
        risk = gate["signals"]["PKB0131"]
        check(math.isfinite(risk) and (gate["branch"] == "H") == (risk >= sw.old.RISK_THRESHOLD),
              "gate threshold drift")
        check(all(gate[k] == original[gate["action"]][k] for k in bi.SOURCE), "wrong gate action")
    expected = {r["arm"]: r for r in g11.derive(rec, original, gates)}
    check(anchors == expected, "G11 fixed-action anchors")
    base = jd.Selection.parse(rec, original[jd.BASE])
    owners = {a: jd.fingerprint(x) for a, x in original.items() if x["readout_arm"] == a}
    check(owners.get(original[jd.BASE]["readout_arm"]) == base.output, "A192 readout")
    jd.diagnose(rec, base, trajectories, owners, original[sw.MERGER]["maps_sha"])
    return gates


def derive(rec, original, binary, trajectories, anchors):
    gates = validate(rec, original, binary, trajectories, anchors)
    flags = {b: gates[b]["branch"] == "H" for b in ("p", "s")}
    for arm, b, high, action in dispatch(flags):
        physical = action in jd.ARMS
        row = (trajectories if physical else original)[action]
        result = bi.copy_action(row, arm, high, action, gates[b]["signals"])
        source = "R12" if physical else "R01"
        owner = "R01" if row["readout_arm"].startswith("@R01/") else source
        result.update(gate_arm=gates[b]["arm"], action_source=source, readout_source=owner)
        yield result


def main(path):
    state = st.get(path)
    ids, specs = registry(state)
    audit = {t: [] for t in PARENTS}
    readers = [jd.blocks(specs[t][0], ids, specs[t][1], audit, t, st.check_stop) for t in PARENTS]
    calls = Counter()
    with bi.Replay(path.parent/"out", list(ARMS)) as replay:
        for sid, *blocks in align(*readers):
            rec = ids[sid]
            results = list(derive(rec, *blocks))
            replay.emit(rec, results)
            for r in results:
                calls[r["action_source"], r["readout_source"], r["readout_arm"]] += 1
    check(sum(calls.values()) == len(ids)*len(ARMS), "incomplete replay")
    origins = [dict(action_source=a, readout_source=b, readout_arm=c, predictions=n)
               for (a, b, c), n in sorted(calls.items())]
    replay.finish(state, actions=ARMS, origins=origins, sources=audit,
                  checked_anchors=["G06", "G11", "R12"], new_forwards=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

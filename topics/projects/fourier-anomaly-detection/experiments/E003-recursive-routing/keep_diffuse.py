"""G50. Restore the local B action under G02/G30 one-layer deletions."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
import math
import os
from pathlib import Path
import sys

import binary_inputs as bi
import component_replay as cr
from control import E, get, sha
import diffuse_replay as dr
import dual_memory as dm
import gate_replay as g
import layer_drop as ld
import paired
from paired import check
import study as st
import switches as sw
from tables import output


PRED = [*dm.PARENTS, "G02", "G15", "G30", "G34", "G35", "R19"]
PARENTS = PRED
SAMPLES = ["A", "calibration"]
OUTPUTS = ["predictions.jsonl", "summary.json", "audit.json", "flows.csv"]
DROPS, HIGH = ld.DROPS, ld.HIGH
SIDE = g.old.SIDE


def binary(drop, high):
    return ld.arm(drop, "pkb", high)


def arm(drop, high):
    check(drop in ld.KEEP and high in HIGH, "unknown deletion or action")
    return dr.name(high, "local") if drop == "all" else f"r50_{drop}_{high}"


SPECS = {arm(d, h): (d, h) for d in DROPS for h in HIGH}
ARMS = list(SPECS)


def config():
    code = get(E / "configs/G30.json")["code"] + [
        "component_replay.py", "diffuse_replay.py", "tables.py", "test_keep_diffuse.py", "KEEP_DIFFUSE.md"]
    return dict(name="G50", kind="replay", program="keep_diffuse.py", decision="records/R50.md",
                parents=PARENTS, pred=PRED, arms=ARMS, samples=SAMPLES, code=list(dict.fromkeys(code)),
                reserve_bytes=1_500_000_000, outputs=OUTPUTS)


def dispatch(branch, high):
    check(branch in ("L", "U", "B") and high in HIGH, "unknown G50 region")
    return {"L": bi.LOW, "U": HIGH[high], "B": SIDE}[branch]


def check_gate(branch, values, *, cp=False):
    check(branch in ("L", "U", "B"), "unknown G02 region")
    names = {"PKB0131", "CP31"} if cp and branch != "L" else {"PKB0131"}
    check(set(values) == names and all(math.isfinite(v) for v in values.values()), "gate fields")
    check((branch != "L") == (values["PKB0131"] >= g.old.RISK_THRESHOLD), "PKB threshold")
    if "CP31" in names:
        ratio = values["CP31"]
        check(0 <= ratio <= 1 and (branch == "U") == (ratio >= g.old.CONCENTRATION_THRESHOLD),
              "CP31 threshold")


def _original(record, original):
    for a in (g.P61, *g.ACTIONS):
        sw.verify(original[a], original, record)
        check(original[a]["arm"] == a, "R01 arm identity")
    p = original[g.P61]
    branch = p["branch"]
    signals = dict(p["signals"])
    if branch == "L":
        low = signals.pop("MS0297")
        check(math.isfinite(low), "P61 low signal")
        action = g.old.LOW_FIXED if low >= g.old.LOW_SWITCH else g.old.LOW_LINEAR
    else:
        action = None if branch == "U" else SIDE
    check_gate(branch, signals, cp=True)
    expected = g.resolve((branch, action, signals), g.disagreement(original))
    check(expected == (branch, p["action"], p["x"]) and p["steps"] == (370 if branch == "U" else 192),
          "P61 track choice")
    cr.same(p, original[p["action"]], sw.MATCH)
    return branch, signals


def _g06(row, original, drop, branch, signals, maps_sha):
    """Rebuild the full or no24 G06 binary witness, including its exact LM readout owner."""
    action = bi.LOW if branch == "L" else bi.HIGH
    expect = bi.copy_action(original[action], binary(drop, "ub"), branch != "L", action, signals)
    expect.update(base=g.P61 if drop == "all" else "r_no24", mode="bin", dual=False,
                  local_used=False, residual_used=branch == "L", tracks={action: 192}, maps_sha=maps_sha)
    check(row == expect, "G06 binary drift")


def _full(record, original, binary_rows, g15, triple, local, live):
    branch, signals = _original(record, original)
    parent = original[g.P61]
    pkb = {"PKB0131": signals["PKB0131"]}
    _g06(binary_rows[binary("all", "ub")], original, "all", branch, pkb, parent["maps_sha"])
    j = binary("all", "j")
    actual = live[j]
    dr.verify_response(actual, live, original)
    cr.same(actual, g15[j], (*sw.MATCH, "action", "branch", "signals", "steps", "x", "gate_arm"))
    check(actual["maps_sha"] == parent["maps_sha"] and actual["signals"] == pkb, "R19 gate")
    mothers = {}
    for high, observed in (("ub", triple), ("j", local)):
        name = arm("all", high)
        action = dispatch(branch, high)
        if high == "ub":
            # G34 retained P61 itself as the physical source on B.
            owner, source = "R01", parent if branch == "B" else original[action]
            extra = dict(base=g.P61, mode="111")
        else:
            owner, source = ("R19", actual) if branch == "U" else ("R01", original[action])
            extra = dict(high="j", mode="local", signals=signals, maps_sha=parent["maps_sha"])
        expected = {key: source[key] for key in bi.SOURCE}
        expected.update(arm=name, branch=branch, action=action, x=None, source_run=owner,
                        source_arm=source["arm"], **extra)
        check(expected == observed[name] and expected["steps"] == 192, "G34/G35 mother drift")
        mothers[high] = expected
    return branch, mothers


def _deleted(drop, original, g06, trajectory, historical, g30):
    prior = historical["r_" + drop]
    branch = prior["branch"]
    action = prior["action"]
    check((branch == "L" and action in (g.old.LOW_FIXED, g.old.LOW_LINEAR)) or
          (branch == "U" and action in (g.old.UP_BASE, g.old.UP_RANK)) or
          (branch == "B" and action == SIDE), "G02 branch and action")
    # G02 wrote a region and winner, without the CP31 ratio. Recheck all fields it saved.
    raw = (branch, None if branch == "U" else action, {})
    ld.historical(drop, raw, g.disagreement(original), original, prior)
    controls = {h: (g06 if binary(drop, h) == ld.ALIAS else g30)[binary(drop, h)] for h in HIGH}
    j = controls["j"]
    signature, signals = j["maps_sha"], j["signals"]
    check(len(signature) == 64 and len(bytes.fromhex(signature)) == 32, "deleted map digest")
    check_gate(branch, signals)
    if drop == "no24":
        extra = g06["b6_h_l"]
        check(extra["branch"] == branch and extra["maps_sha"] == signature
              and extra["signals"]["PKB0131"] == signals["PKB0131"], "no24 CP31 witness")
        check_gate(branch, extra["signals"], cp=True)
        fixed = bi.LOW if branch == "L" else action
        check(extra["arm"] == "b6_h_l" and extra["action"] == fixed and extra["x"] == prior["x"]
              and extra["steps"] == (370 if branch == "U" else 192), "no24 trajectory drift")
        cr.same(extra, original[fixed], (*sw.MATCH, "readout_arm"))
    for high, row in controls.items():
        if binary(drop, high) == ld.ALIAS:
            _g06(row, original, drop, branch, signals, signature)
        else:
            expected = ld.dispatch(drop, "pkb", high, (branch != "L", signals), signature, original, trajectory)
            check(row == expected, "G30 physical dispatch drift")
        check(row["steps"] == 192, "non-simple source")
    return branch, controls


def combine(drop, high, branch, control, original):
    """No labels or output scores enter the decision."""
    action = dispatch(branch, high)
    source = original[SIDE] if branch == "B" else control
    check(source["action"] == action and source["steps"] == 192, "action routing drift")
    result = {key: source[key] for key in bi.SOURCE}
    owner = "R12" if action == dr.J else "R01"
    result.update(arm=arm(drop, high), branch=branch, action=action, x=None, high=high, mode="local",
                  region_arm="r_" + drop, binary_arm=binary(drop, high), parent_arm=arm("all", high),
                  cp_pass=None if branch == "L" else branch == "U",
                  signals=control["signals"], maps_sha=control["maps_sha"],
                  action_source=owner, readout_source="R01" if source["readout_arm"].startswith("@R01/") else owner)
    return result


def derive(record, original, g06, trajectory, g11, g02, g15, g30, g34, g35, live, flows):
    check(g15 == {r["arm"]: r for r in dm.derive(record, original, g06, trajectory, g11)}, "G15 drift")
    old_branch, mothers = _full(record, original, g06, g15, g34, g35, live)
    results = []
    for drop in DROPS:
        branch, controls = _deleted(drop, original, g06, trajectory, g02, g30)
        for high, control in controls.items():
            row = combine(drop, high, branch, control, original)
            source = (trajectory if row["action_source"] == "R12" else original)[row["action"]]
            cr.same(row, source, bi.SOURCE)
            mother = mothers[high]
            if old_branch == branch:
                cr.same(row, mother, sw.MATCH)
            if row["selected"] == mother["selected"]:
                cr.same(row, mother, sw.INPUT + g.READOUT)
            if branch != "B":
                cr.same(row, control, bi.SOURCE)
            results.append(row)
            size = paired.label(record) if record["role"] == "A" else "calibration"
            key = (record["dataset"], record["product"], record["role"], size, row["arm"],
                   old_branch, branch, mother["action"], row["action"])
            gap = row["score"] - mother["score"]
            flows[key].update(images=1, to_b=int(branch == "B" and old_branch != "B"),
                              from_b=int(old_branch == "B" and branch != "B"),
                              risk_delta=row["signals"]["PKB0131"]-original[g.P61]["signals"]["PKB0131"],
                              set_changed=int(row["selected"] != mother["selected"]),
                              order_changed=int(row["order"] != mother["order"]), score_changed=int(gap != 0),
                              score_delta=gap, abs_delta=abs(gap),
                              binary_set_changed=int(row["selected"] != control["selected"]),
                              binary_score_delta=row["score"] - control["score"])
    return results


def registry(state):
    cfg = state["config"]
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and cfg["name"] == "G50" and cfg["kind"] == "replay"
          and cfg["samples"] == SAMPLES and cfg["parents"] == PARENTS and cfg["pred"] == PRED
          and cfg["arms"] == ARMS and cfg["outputs"] == OUTPUTS, "G50 specification")
    samples = [st.manifest(k) for k in SAMPLES]
    check(state["samples"] == {p.stem: sha(p) for p in samples}, "sample drift")
    ids = paired.manifests(*samples)
    runs = {tag: st.info(tag) for tag in PARENTS}
    check(state["parents"] == [r[0].name for r in runs.values()]
          and state["receipts"] == {t: r[2]["receipt"] for t, r in runs.items()}, "parent drift")
    cpu = {"G02": (["R01"], g.ARMS), "G06": (["R01"], list(dm.bg.ARMS)),
           "G11": (["R01", "G06", "G07"], list(dm.g11.ARMS)), "G15": (dm.PARENTS, list(dm.ARMS)),
           "G30": (ld.PARENTS, ld.ARMS), "G34": (cr.PRED, cr.ARMS), "G35": (dr.PRED, dr.ARMS)}
    specs = {}
    for tag, (_, frozen, _, files) in runs.items():
        src = frozen["config"]
        wanted = dict(state["samples"])
        if tag == "G30":
            wanted["support"] = sha(st.manifest("support"))
        check(src["name"] == tag and frozen["samples"] == wanted and files
              and all(Path(f).name == "predictions.jsonl" for f in files), "source role or path")
        if tag in cpu:
            parents, arms = cpu[tag]
            check(src["kind"] == "replay" and src["parents"] == parents
                  and src["pred"] == (ld.PRED if tag == "G30" else parents), "source protocol")
            for i, t in enumerate(parents):
                if t in runs:
                    check(frozen["parents"][i] == runs[t][0].name
                          and frozen["receipts"][t] == state["receipts"][t], "receipt mismatch")
            overview = get(st.path_for(tag, "out/summary.json"))
            check(overview["arms"] == arms, "source arms")
            if tag == "G30":
                check(src["program"] == "layer_drop.py" and overview["alias"] == ld.ALIAS
                      and overview["historical_checks"] == len(ids)*len(DROPS)
                      and overview["alias_checks"] == len(ids), "G02/G30 prior acceptance")
        else:
            arms = src["arms"]
            check(src["model"] == g.MODEL and src["size"] == 672 and src["k"] == 192 and not src["audit"]
                  and src["dtype"] == "BF16" and not src["tf32"] and src["backend"] == "sdpa"
                  and src["readout"] == "all; FP32 log_softmax Yes 9454 - No 2753", "physical source")
            if tag == "R01":
                check(src["write_cache"] and not src["cache_run"] and set(g.ACTIONS) <= set(arms), "R01")
            if tag == "R12":
                check(src["extension"] == "joint_router" and src["check_arms"] and arms == list(dm.jd.ARMS)
                      and src["cache_run"] == src["reuse_index"]["source"] == runs["R01"][0].name,
                      "R12 ancestry")
            if tag == "R19":
                check(src["extension"] == "live_cuts" and src["check_arms"] and binary("all", "j") in arms
                      and runs["R01"][0].name in frozen["parent_run_ids"]
                      and all(frozen["cpu"][t]["receipt"] == state["receipts"][t] for t in ("G06", "G15")),
                      "R19 ancestry")
        specs[tag] = files, arms
    return ids, specs


def main(path):
    state = get(path)
    ids, specs = registry(state)
    folder = path.parent / "out"
    flows = defaultdict(Counter)
    with ExitStack() as stack, bi.Replay(folder, ARMS) as replay:
        files, arms = specs["R19"]
        index = cr.indexed([stack.enter_context(open(p, "rb")) for p in files], arms)
        check(index.keys() == ids.keys(), "R19 coverage")
        physical = dm.align(*(ld.stream(specs[t], ids) for t in dm.PARENTS))
        extra = [ld.stream(specs[t], ids) for t in ("G02", "G15", "G30", "G34", "G35")]
        for i, ((sid, *base), *others) in enumerate(zip(physical, *extra, strict=True), 1):
            if i % 500 == 0:
                st.check_stop()
                print(i, flush=True)
            check(sid in index and all(s == sid for s, _ in others), "sample order or duplicate")
            rows = [x for _, x in others]
            live = cr.consume(index, sid, arms)
            replay.emit(ids[sid], derive(ids[sid], *base, *rows, live, flows))
    check(not index and replay.seen == ids.keys(), "unmatched records")
    fields = ("dataset", "product", "role", "size", "arm", "old_branch", "new_branch", "old_action", "new_action")
    check(sum(v["images"] for v in flows.values()) == len(ids)*len(ARMS), "route totals")
    output(folder, "flows", (dict(zip(fields, key, strict=True), **v) for key, v in sorted(flows.items())))
    replay.finish(state, historical_checks=len(ids)*len(DROPS), binary_checks=len(ids)*len(ARMS),
                  full_fork_checks=2*len(ids), full_binary_checks=2*len(ids), cp_source="G02",
                  extra_cp_witness="b6_h_l", alias=ld.ALIAS, new_forwards=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

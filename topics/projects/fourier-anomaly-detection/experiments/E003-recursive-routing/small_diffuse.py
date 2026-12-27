"""G70. Original PKB/CP31 with full, typical or whole middle banks, no LM calls."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import os
from pathlib import Path
import sys

import numpy as np

import binary_inputs as bi
import component_replay as cr
import diffuse_replay as dr
import dual_memory as dm
import exchange_fit as ex
import gate_replay as g
import keep_diffuse as kd
import layer_drop as ld
import map_store as maps
from paired import check, label, write
import row_gate as rg
import row_verify as rv
from runio import product
import study as st
import switches as sw
from tables import output


BANKS = ("full", "typical", "whole")
HIGH = ld.HIGH
SAMPLES = ["support", "A", "calibration"]
EXTRA = {"G15": list(dm.ARMS), "G22": rg.names("G22"), "G34": cr.ARMS, "G35": dr.ARMS}
PRED = [*dm.PARENTS, *EXTRA, "R19"]
PARENTS = [*PRED, "G17", "D09", "Q09", "D22", "Q22"]
OUTPUTS = [*ld.OUTPUTS, "flows.csv"]
CODE = list(dict.fromkeys([*ex.CODE, "exchange_fit.py", "component_replay.py",
                           "diffuse_replay.py", "keep_diffuse.py", "test_keep_diffuse.py",
                           "test_small_diffuse.py", "SMALL_DIFFUSE.md", "stage_small_diffuse.py"]))


def arm(bank, high, local):
    check(bank in BANKS and high in HIGH and type(local) is bool, "unknown G70 cell")
    if bank == "full":
        return dr.name(high, "local" if local else "absorb")
    if high == "ub" and not local:
        return rg.named("G22", bank, "pkb")
    return f"r70_{bank}_{high}_{'local' if local else 'bin'}"


CELLS = {arm(b, h, local): (b, h, local) for b in BANKS for h in HIGH for local in (True, False)}
SPECS = {a: spec for a, spec in CELLS.items() if a.startswith("r70_")}
ARMS = list(SPECS)


def config():
    return dict(name="G70", kind="replay", program="small_diffuse.py", decision="records/R70.md",
                samples=SAMPLES, parents=PARENTS, pred=PRED, arms=ARMS, outputs=OUTPUTS,
                code=CODE.copy(), reserve_bytes=1_500_000_000)


def registry(state):
    cfg = state["config"]
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
          all(cfg[k] == v for k, v in config().items() if k not in ("code", "reserve_bytes")),
          "G70 specification")
    samples = {r: st.sha(st.manifest(r)) for r in SAMPLES}
    check(samples == state["samples"], "G70 samples")
    query = {r: samples[r] for r in ("A", "calibration")}
    runs = {t: st.info(t) for t in PARENTS[len(dm.PARENTS):]}
    base = runs["G15"][1]
    ids, specs = dm.registry(base)
    roots = base["parents"] + [v[0].name for v in runs.values()]
    receipts = {**base["receipts"], **{t: v[2]["receipt"] for t, v in runs.items()}}
    check(roots == state["parents"] and receipts == state["receipts"], "G70 parent drift")
    by_tag = dict(zip(PARENTS, roots, strict=True))
    for tag, (_, frozen, _, files) in runs.items():
        want = query if tag in ("G15", "G34", "G35", "R19") else (
            {"support": samples["support"]} if tag in ("D09", "D22") else samples)
        src = frozen["config"]
        check(src["name"] == tag and want == frozen["samples"], "parent roles")
        if "receipts" in frozen:
            for t, run in zip(src["parents"], frozen["parents"], strict=True):
                if t in receipts:
                    check(frozen["receipts"][t] == receipts[t] and run == by_tag[t], "receipt mismatch")
        if tag in EXTRA:
            arms = st.get(st.path_for(tag, "out/summary.json"))["arms"]
            check(src["kind"] == "replay" and files and arms == EXTRA[tag] and
                  all(Path(p).name == "predictions.jsonl" for p in files), "parent arms")
            specs[tag] = files, arms
    for tag, deps in (("G34", cr.PRED), ("G35", dr.PRED), ("G17", ld.sg.PARENTS)):
        check(runs[tag][1]["config"]["parents"] == deps, "gate ancestry")
    gc = runs["G22"][1]["config"]
    check(gc["program"] == "row_gate.py" and gc["maps"] == "Q22"
          and gc["parents"] == ["R01", "G06", "G17", "Q09", "D09", "D22", "Q22"],
          "row gate ancestry")
    _, live, _, files = runs["R19"]
    src = live["config"]
    check(files and src["extension"] == "live_cuts" and src["check_arms"] and not src["audit"]
          and src["k"] == 192 and src["size"] == 672 and src["model"] == g.MODEL
          and src["dtype"] == "BF16" and not src["tf32"] and src["backend"] == "sdpa"
          and src["readout"] == "all; FP32 log_softmax Yes 9454 - No 2753"
          and arm("full", "j", False) in src["arms"] and by_tag["R01"] in live["parent_run_ids"]
          and all(live["cpu"][t]["receipt"] == receipts[t] for t in ("G06", "G15")), "live witness")
    specs["R19"] = files, src["arms"]
    q = runs["Q22"][1]
    qc = q["config"]
    check(qc["maps"] == "Q09" and qc["map_pool"] == "full" and not qc["audit"]
          and qc["arms"] == list(rv.ALL) and qc["focus"] == "row_subset"
          and qc["prompt_source"] == runs["Q09"][1]["config"]["prompt_source"] == by_tag["R01"]
          and by_tag["Q09"] in q["parent_run_ids"], "row query ancestry")
    for t in ("D09", "D22"):
        check(q["cpu"][t] == dict(run_id=by_tag[t], receipt=receipts[t]), "support receipt")
    path = st.path_for("D22", "out/summary.json")
    book = st.get(path)
    check(book["methods"] == list(ex.MODES) and path.parent == st.R / qc["row_directory"]
          and st.sha(path) == q["assets"][str(path)], "row catalog")
    for key, data in book["products"].items():
        file = st.path_for("D22", f"out/{key}.npy")
        check(st.sha(file) == data["sha256"] == q["assets"][str(file)], "D22 positions")
        for tap in rv.mem.FIELDS:
            methods = data["fields"][tap]["methods"]
            for bank in BANKS[1:]:
                check(methods[bank]["count"] == data["n"] * 576 and
                      methods[bank]["bytes"] == data["n"] * rv.mem.BLOCK_BYTES, "row budget")
    root = st.TASKS / by_tag["R01"]
    stamp = st.get(root / "review.json")["details"]["cache_index"]
    check(st.sha(root / "cache_index.json") == stamp, "prompt digest")
    prompts = st.get(root / "cache_index.json")
    check(prompts.keys() == ids.keys(), "prompt coverage")
    return ids, specs, prompts, stamp, book["products"]


def verify_fits(parent, fits):
    """Verify PKB parameter identity, including the unchanged merger contribution."""
    original = parent[0]["all"]
    for bank in BANKS:
        norm, stats = fits[bank]
        check(all(np.array_equal(a, b) for a, b in
                  zip(norm["PKB0131"], stats["pkb"]["mad"], strict=True)), "PKB fit drift")
        for a, b in zip(original["layers"], norm["layers"], strict=True):
            check(np.array_equal(a[:, 0], b[:, 0]), "merger support drift")
        if bank == "full":
            for key in ("PKB0131", "layers"):
                check(all(np.array_equal(a, b) for a, b in
                          zip(original[key], norm[key], strict=True)), "full support drift")


def regions(data, fits):
    """The gate receives only the query fields and product-specific support fits."""
    decisions = {}
    for bank in BANKS:
        x, fitted = data[bank], fits[bank]
        ex.pc.validate(x, (4, 576))
        check(np.array_equal(x[0], data["full"][0]), "merger moved")
        # Fixed LF on L means no MS fit is needed. Reuse G06's original CP arithmetic.
        b, action, signals = dm.bg.classify("b6_p_l", x, fitted[0])
        kd.check_gate(b, signals, cp=True)
        check(action == {"L": bi.LOW, "U": None, "B": kd.SIDE}[b], "CP dispatch")
        check(rg.score(x, fitted)["pkb"] == (b != "L", signals["PKB0131"]), "G22 PKB mismatch")
        decisions[bank] = b, signals, g.sha_array(x)
    return decisions


def verify(item, data, parent, choices, blocks):
    original, binary, traj, low, g15, g22, g34, g35, live = blocks
    check(g15 == {r["arm"]: r for r in dm.derive(item, original, binary, traj, low)}, "G15 actions")
    g.verify_parents(original, data["full"], parent[0])
    old, mothers = kd._full(item, original, binary, g15, g34, g35, live)
    for name in (bi.LOW, bi.HIGH, kd.SIDE, dr.J):
        source = (traj if name == dr.J else original)[name]
        check(source["arm"] == source["action"] == name and source["steps"] == 192,
              "incomplete fixed-action evidence")
    branch, signals, stamp = choices["full"]
    p = original[g.P61]
    check(branch == old and stamp == p["maps_sha"]
          and signals == {k: v for k, v in p["signals"].items() if k != "MS0297"},
          "P61 full branch or score")
    existing = {}
    for high, src in (("ub", binary), ("j", g15)):
        name = arm("full", high, False)
        existing[name] = src[name]
        existing[arm("full", high, True)] = mothers[high]
    for bank in BANKS[1:]:
        branch, signals, _ = choices[bank]
        name = arm(bank, "ub", False)
        expected = rg.decision(branch != "L", signals["PKB0131"], name, "pkb", data[bank], original)
        check(expected == g22[name], "G22 PKB witness")
        existing[name] = g22[name]
    check(set(existing) == CELLS.keys() - SPECS.keys(), "missing controls")
    return existing


def replay_cell(bank, high, local, choice, original, traj):
    region, signals, stamp = choice
    name = arm(bank, high, local)
    action = dr.dispatch(region, high, "local" if local else "absorb")
    source = "R12" if action == dr.J else "R01"
    row = (traj if source == "R12" else original)[action]
    check(row["action"] == row["arm"] == action and row["steps"] == 192, "physical action")
    out = bi.copy_action(row, name, region != "L", action,
                         signals if local else {"PKB0131": signals["PKB0131"]})
    if local:
        out["branch"] = region
    out.update(region=region, high=high, mode="local" if local else "bin",
               maps_sha=stamp, query_mode=bank, fit_mode=bank, cp31=signals.get("CP31"),
               parent_arm=arm("full", high, local), binary_arm=arm(bank, high, False),
               action_source=source, readout_source="R01" if row["readout_arm"].startswith("@R01/") else source)
    return out


def derive(item, data, parent, fits, blocks, flows):
    choices = regions(data, fits)
    existing = verify(item, data, parent, choices, blocks)
    cells = {a: replay_cell(b, h, local, choices[b], blocks[0], blocks[2])
             for a, (b, h, local) in CELLS.items()}
    for a, prior in existing.items():
        # G35's live J can have a different physical owner from R12.
        cr.same(cells[a], prior, (*sw.MATCH, "arm", "action", "branch", "x", "steps"))
    size = label(item) if item["role"] == "A" else "calibration"
    for name, row in cells.items():
        mother, binary = cells[row["parent_arm"]], cells[row["binary_arm"]]
        old, new = mother["region"], row["region"]
        if new != "B":
            cr.same(row, binary, bi.SOURCE)
        for ref in (mother, binary):
            if row["action"] == ref["action"]:
                cr.same(row, ref, bi.SOURCE)
            if row["selected"] == ref["selected"]:
                cr.same(row, ref, sw.INPUT + g.READOUT)
        key = (item["dataset"], item["product"], item["role"], size, name, mother["arm"],
               binary["arm"], old, new, mother["action"], row["action"], binary["action"])
        risk, prev = row["signals"]["PKB0131"], mother["signals"]["PKB0131"]
        gap, local_gap = row["score"] - mother["score"], row["score"] - binary["score"]
        flows[key].update(
            images=1, to_b=int(new == "B" and old != "B"), from_b=int(old == "B" and new != "B"),
            risk_sum=risk, parent_risk_sum=prev, risk_delta=risk-prev, risk_abs_delta=abs(risk-prev),
            cp_n=int(new != "L"), cp_sum=row["cp31"] or 0.,
            parent_cp_n=int(old != "L"), parent_cp_sum=mother["cp31"] or 0.,
            set_changed=int(row["selected"] != mother["selected"]),
            order_changed=int(row["order"] != mother["order"]), score_changed=int(gap != 0),
            score_delta=gap, abs_delta=abs(gap),
            binary_set_changed=int(row["selected"] != binary["selected"]),
            binary_order_changed=int(row["order"] != binary["order"]),
            binary_score_changed=int(local_gap != 0), binary_score_delta=local_gap,
            binary_abs_delta=abs(local_gap))
    return [cells[a] for a in ARMS]


def transitions(flows, n):
    fields = ("dataset", "product", "role", "size", "arm", "parent", "binary_arm",
              "old_branch", "new_branch", "old_action", "new_action", "binary_action")
    counts = Counter()
    for key, values in sorted(flows.items()):
        counts[key[4]] += values["images"]
        yield dict(zip(fields, key, strict=True), **values)
    check(counts == {a: n for a in CELLS}, "incomplete gate transitions")


def aligned(ids, specs):
    with ExitStack() as stack:
        files, arms = specs["R19"]
        index = cr.indexed([stack.enter_context(open(p, "rb")) for p in files], arms)
        check(index.keys() == ids.keys(), "R19 sample coverage")
        first = dm.align(*(ld.stream(specs[t], ids) for t in dm.PARENTS))
        for (sid, *base), *others in zip(first, *(ld.stream(specs[t], ids) for t in EXTRA), strict=True):
            check(sid in index and all(s == sid for s, _ in others), "duplicate or misaligned source")
            yield ids[sid], (*base, *(x for _, x in others), cr.consume(index, sid, arms))
        check(not index, "unused R19 samples")


def main(path):
    state = st.get(path)
    ids, specs, prompts, stamp, book = registry(state)
    folder = path.parent / "out"
    flows, sources = defaultdict(Counter), Counter()
    changes, maximum = 0, 0.
    with maps.Evidence("Q09") as q09, rv.RowEvidence("Q22") as q22, bi.Replay(folder, ARMS) as replay:
        # Only the data provenance helpers are shared with G38. No G38 gate or arm is read.
        parents, fits, audit = ex.prepare(q09, q22, book)
        for key in book:
            verify_fits(parents[key], fits[key])
        write(folder / "fits.json", audit)
        for i, (item, blocks) in enumerate(aligned(ids, specs), 1):
            if i % 500 == 0:
                st.check_stop()
                print(i, flush=True)
            key = product(item)
            data, (changed, gap) = ex.inputs(item, q09, q22, book[key], prompts[item["id"]], blocks[0][g.P61])
            changes += changed
            maximum = max(maximum, gap)
            results = derive(item, data, parents[key], fits[key], blocks, flows)
            replay.emit(item, results)
            for r in results:
                sources[r["arm"], r["action"], r["action_source"], r["readout_source"], r["readout_arm"]] += 1
    check(replay.seen == ids.keys() and sum(sources.values()) == len(ids)*len(ARMS), "missing actions")
    output(folder, "flows", transitions(flows, len(ids)))
    lineage = [dict(arm=a, action=b, action_source=c, readout_source=d, readout_arm=e, images=n)
               for (a, b, c, d, e), n in sorted(sources.items())]
    replay.finish(state, cells=CELLS, origins=lineage, cache_index=stamp, maps=["Q09", "Q22"],
                  threshold=g.old.RISK_THRESHOLD, concentration=g.old.CONCENTRATION_THRESHOLD,
                  witness_changed=changes, witness_max_abs=maximum, parent_checks=6*len(ids),
                  original_checks=len(ids), gate_checks=len(ids)*len(BANKS), new_forwards=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

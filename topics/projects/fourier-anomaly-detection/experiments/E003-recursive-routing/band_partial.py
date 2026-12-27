"""G41. Factor the registered within-band permutation by the actual R19 branch."""
from collections import Counter, defaultdict
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

import binary_inputs as bi
import donor_audit as da
import gate_replay as g
import one_side
from paired import check, label, manifests, product
import reuse
import simple_gate as sg
import study as st
from swap_plan import BIN, PARENT
import swap_router as swap
import switches
from tables import output


GATE = "e17_p_no_mean"
R19 = [GATE, "m15_p_lf_j", PARENT]
SPECS = {"r41_bin_l": "L", "r41_bin_h": "H"}
ARMS = list(SPECS)
PRED = ["R19", "R23"]
PARENTS = [*PRED, "R01", "D23"]
SAMPLES = ["A", "calibration"]
OUTPUTS = ["predictions.jsonl", "summary.json", "audit.json", "bands.csv"]
CODE = ["band_partial.py", "test_band_partial.py", "BAND_PARTIAL.md", "swap_plan.py", "swap_router.py",
        "donor_audit.py", "gate_replay.py", "simple_gate.py", "binary_inputs.py", "binary_gate.py",
        "switches.py", "reuse.py", "one_side.py", "impact.py", "map_store.py", "reference_gate.py",
        "support_pairs.py", "paired.py", "tables.py"]


def config():
    return dict(name="G41", kind="replay", program="band_partial.py", decision="records/R41.md",
                parents=PARENTS, pred=PRED, samples=SAMPLES, arms=ARMS, outputs=OUTPUTS,
                code=CODE, reserve_bytes=300_000_000)


def registry(state):
    cfg = state["config"]
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and all(
        cfg[k] == v for k, v in config().items() if k not in ("reserve_bytes", "code")), "G41 config")
    paths = [st.manifest(r) for r in SAMPLES]
    check(state["samples"] == {p.stem: st.sha(p) for p in paths}, "sample hashes")
    ids = manifests(*paths)
    src = {k: st.info(k) for k in PARENTS}
    check(state["parents"] == [r[0].name for r in src.values()]
          and state["receipts"] == {k: v[2]["receipt"] for k, v in src.items()}, "parent receipts")
    for tag, (_, frozen, _, files) in src.items():
        c = frozen["config"]
        check(c["name"] == tag and frozen["samples"] == state["samples"], "parent sample drift")
        if tag == "D23":
            continue
        check(files and all(Path(p).name == "predictions.jsonl" for p in files)
              and all(c[k] == reuse.PROTOCOL[k] for k in ("model", "readout", "size", "dtype",
                                                            "backend", "tf32", "k"))
              and not c["audit"], "physical protocol")
    root, frozen, _, _ = src["R01"]
    before, after = (src[k][1] for k in PRED)
    first, second = before["config"], after["config"]
    assignment = st.path_for("D23", "out/assignment.json")
    check(frozen["config"]["write_cache"] and first["extension"] == "live_cuts"
          and first["arms"] == R19 and not first["cache_run"] and not first.get("reuse_index")
          and second["extension"] == "swap_router" and second["offline_only"]
          and second["arms"] == swap.ARMS and second["prompt_source"] == second["cache_run"] == root.name
          and root.name in before["parent_run_ids"] and root.name in after["parent_run_ids"]
          and src["R19"][0].name in after["parent_run_ids"]
          and after["cpu"]["D23"] == dict(run_id=src["D23"][0].name, receipt=state["receipts"]["D23"])
          and before["cpu"]["G18"]["receipt"] == src["D23"][1]["receipts"]["G18"]
          and st.R / second["assignment"] == assignment
          and st.sha(assignment) == after["assets"][str(assignment)], "physical ancestry")
    index = root / "cache_index.json"
    proof = st.get(root / "review.json")["details"]["cache_index"]
    check(st.sha(index) == proof, "R01 cache index")
    entries = st.get(index)
    table = st.get(assignment)
    check(entries.keys() == ids.keys() and len(table) == len(ids)
          and st.digest(table) == st.get(st.path_for("D23", "out/summary.json"))["assignment"],
          "assignment or cache population")
    ix = second["reuse_index"]
    check(ix["source"] == root.name and ix["sha"] == after["assets"][str(st.R / ix["path"])],
          "R01 readout index")
    cert = st.R / "bank/certified.json"
    check(st.sha(cert) == frozen["assets"][str(cert)], "R01 normal support")
    return ids, entries, table, {k: src[k][3] for k in PRED}, ix, st.get(cert)["products"], proof


def models(ids, locked):
    result = {}
    for key in sorted({product(item) for item in ids.values()}):
        name = "/".join(key)
        root = st.R / "bank" / name
        bank = st.get(root / "verified.json")
        check(bank["product"] == name and bank["revision"] == g.MODEL
              and st.sha(root / "normal.npy") == locked[name], "product support")
        normal = np.load(root / "normal.npy", allow_pickle=False)
        result[key] = sg.learn(normal)[0]["p"], bank["files"]["bank.safetensors"]["sha"]
    return result


def with_gate(row, parent):
    """Attach only authenticated gate metadata to the receiver's R23 observation."""
    check(parent["arm"] in (PARENT, *ARMS) and row["arm"] == row["action"] == BIN
          and row["parent_arm"] == PARENT and row["offline_only"]
          and row["source_visual"] == parent["visual_hash"] and parent["gate_arm"] == GATE
          and row["branch"] in ("L", "H") and all(row[k] == parent[k] for k in (*switches.INPUT, "branch")),
          "R23 receiver or gate mismatch")
    fields = {k: parent[k] for k in ("signals", "maps_sha", "merger_sha", "gate_arm")}
    check(all(row[k] == v for k, v in fields.items() if k in row), "conflicting R23 gate fields")
    return dict(row, **fields)


def owner(block, row, index=None):
    """Require the first actual owner of this sample's sorted input, including R01 reuse."""
    signature = {k: row[k] for k in g.SIGNATURE}
    reused = index.lookup(row["id"], signature, row["selected"]) if index is not None else None
    if reused is not None:
        name, values = reused
        check(row["readout_arm"] == "@R01/" + name and all(row[k] == v for k, v in values.items()),
              "indexed R01 readout")
    else:
        first = next(v for v in block.values() if v["selected"] == row["selected"])
        check(first["readout_arm"] == first["arm"] == row["readout_arm"]
              and all(first[k] == row[k] for k in (*switches.INPUT, *g.READOUT)), "local readout owner")


def aligned(ids, files, index):
    original = {}
    for sid, block in switches.blocks(files["R19"], R19):
        check(sid in ids and sid not in original and list(block) == R19, "R19 IDs or arms")
        row = block[PARENT]
        same = block[GATE]
        check(all(row[k] == same[k] for k in (*switches.INPUT, "branch", "signals", "maps_sha", "merger_sha")),
              "R19 no_mean disagreement")
        owner(block, row)
        original[sid] = row
    check(original.keys() == ids.keys(), "missing R19 images")
    for sid, block in switches.blocks(files["R23"], swap.ARMS):
        check(sid in original and list(block) == swap.ARMS, "R23 IDs or arms")
        owner(block, block[BIN], index)
        yield ids[sid], original.pop(sid), block[BIN]
    check(not original, "missing R23 images")


def verify(item, parent, row, table, cached, model):
    maps, pos, qpos, signature = cached
    image = signature["visual_hash"]
    check(parent["arm"] == PARENT and all(parent[k] == signature[k] for k in g.SIGNATURE)
          and parent["merger_sha"] == g.sha_array(maps[0]) and parent["maps_sha"] == g.sha_array(maps),
          "R19 cache identity")
    norm, stats = model
    z = g.old.standardize(maps[None].astype(float), norm["layers"]).mean(1)
    high, score = sg.classify(stats["no_mean"], sg.raw(z)["no_mean"])
    branch = "H" if high[0] else "L"
    check(parent["signals"] == dict(gate_value=float(score[0])) and parent["branch"] == branch
          and parent["action"] == ("j12_joint" if high[0] else bi.LOW) and parent["steps"] == 192
          and parent["x"] is None and table[image]["branch"] == branch
          and table[image]["order"] == parent["order"], "R19 gate or D23 plan")
    merged = with_gate(row, parent)
    for r in (parent, merged):
        one_side.parse(r, item, 192)
        live = np.ones(613, bool)
        live[qpos] = False
        live[qpos[r["selected"]]] = True
        check(g.sha_array(pos[:, :, live]) == r["position_hash"], "compressed position drift")
    order, meta = swap.select(BIN, image, table, maps[0])
    check(row["order"] == order.tolist() and all(row[k] == v for k, v in meta.items()),
          "R23 bin permutation")
    if row["selected"] == parent["selected"]:
        check(all(row[k] == parent[k] for k in g.READOUT), "same set changed readout")
    return merged


def cross(parent, merged):
    """Select one complete observation per corner, using only the original branch."""
    for name, branch in SPECS.items():
        use_bin = parent["branch"] == branch
        src = merged if use_bin else parent
        source = "R23" if use_bin else "R19"
        row = {k: src[k] for k in (*bi.SOURCE, "branch", "action", "x", "signals",
                                    "maps_sha", "merger_sha", "gate_arm")}
        row.update(arm=name, parent_arm=PARENT, source_arm=src["arm"], gate_source="R19",
                   selection_source=source, permuted=use_bin, offline_only=True,
                   readout_source="R01" if src["readout_arm"].startswith("@R01/") else source)
        yield row


def detail(parent, merged, children, a):
    check([v["arm"] for v in children] == ARMS and {v["source_arm"] for v in children} == {PARENT, BIN},
          "incomplete crossing")
    metrics = da.overlap(parent["order"], merged["order"])
    geom = da.geometry(a, parent["order"], merged["order"], True)
    check(metrics["displaced"] <= geom["bin_max_displaced"] and metrics["shared"] == merged["shared"],
          "impossible band displacement")
    metrics.update(images=1, changed_order=int(parent["order"] != merged["order"]),
                   moved_slots=sum(i != j for i, j in zip(parent["order"], merged["order"], strict=True)),
                   score_changed=int(parent["score"] != merged["score"]),
                   position_changed=int(parent["position_hash"] != merged["position_hash"]),
                   full_bin_rows=geom["full_bin_rows"], partial_bin_rows=geom["partial_bin_rows"],
                   bin_max_displaced=geom["bin_max_displaced"],
                   expected_displaced_x24=192*24 - geom["bin_overlap_numerator"])
    for row in children:
        name = row["arm"]
        use = SPECS[name] == parent["branch"]
        src = merged if use else parent
        check(row["source_arm"] == src["arm"] and row["permuted"] == use
              and all(row[k] == src[k] for k in (*bi.SOURCE, "branch", "action", "signals", "maps_sha")),
              "partial replay changed an observation")
        metrics[name + "_bin"] = int(use)
        metrics[name + "_original"] = int(not use)
        metrics[name + "_displaced"] = metrics["displaced"] if use else 0
        metrics[name + "_changed_set"] = metrics["changed_set"] if use else 0
    return metrics


def bands(counts):
    keys = sorted(next(iter(counts.values())))
    for dataset, prod in sorted({k[:2] for k in counts}):
        for role, sizes in (("A", ("normal", "tiny", "other")), ("calibration", ("calibration",))):
            for branch in ("L", "H"):
                for size in sizes:
                    values = counts.get((dataset, prod, role, branch, size), Counter())
                    yield dict(dataset=dataset, product=prod, role=role, branch=branch, size=size,
                               **{k: values[k] for k in keys})


def main(path):
    state = st.get(path)
    ids, entries, table, files, ix, locked, proof = registry(state)
    fitted = models(ids, locked)
    out = path.parent / "out"
    counts, totals, seen = defaultdict(Counter), defaultdict(Counter), set()
    with reuse.Reader(ix["path"], ix["sha"], source_run=ix["source"]) as index, bi.Replay(out, ARMS) as replay:
        for i, (item, parent, raw) in enumerate(aligned(ids, files, index)):
            if i % 500 == 0:
                st.check_stop()
                print(i, flush=True)
            sid = item["id"]
            key = hashlib.sha256(sid.encode()).hexdigest()
            cache = st.R / "cache/prompts" / key[:2] / (key + ".safetensors")
            model, bank = fitted[product(item)]
            cached = g.read_cache(cache, item, entries[sid], bank)
            merged = verify(item, parent, raw, table, cached, model)
            image = parent["visual_hash"]
            check(image not in seen, "duplicate visual ID")
            seen.add(image)
            children = list(cross(parent, merged))
            metrics = detail(parent, merged, children, cached[0][0])
            size = label(item) if item["role"] == "A" else "calibration"
            counts[(*product(item), item["role"], parent["branch"], size)].update(metrics)
            totals[item["dataset"], item["role"], parent["branch"], size].update(metrics)
            replay.emit(item, children)
    check(seen == table.keys() and sum(v["images"] for v in counts.values()) == len(ids),
          "missing images or assignments")
    output(out, "bands", bands(counts))
    by_dataset = [dict(dataset=d, role=r, branch=b, size=s, **v) for (d,r,b,s),v in sorted(totals.items())]
    replay.finish(state, by_dataset=by_dataset, changed_branch=SPECS, gate_source="R19",
                  cache_index=proof, gate_threshold=g.old.RISK_THRESHOLD, new_forwards=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

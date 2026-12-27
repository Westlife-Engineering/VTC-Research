"""D89. Spatial selection changes and the first departure from the other final set."""
from collections import Counter, defaultdict
import csv
import hashlib
import os
from pathlib import Path
import struct
import sys

import numpy as np

import paired as p
from paired import check


PARENT = "c18_p_j"
RUNS = {"R27": ("r27_full1", "r27_zero"), "R71": ("r71_direction",),
        "R74": ("r74_vote", "r74_random", "r74_vote_quota", "r74_random_quota"),
        "R79": ("r79_mixed8", "r79_raw8", "r79_mixed4"), "R46": ("r46_raw_only",)}
ARMS = tuple(a for names in RUNS.values() for a in names)
TABLES = ("axes", "paths", "flows", "thresholds")
SIDE, N, K = 24, 576, 192
TOP = (1 << 48)-1
BOTTOM = TOP << (N-48)
FIELDS = ("ref_selected", "selected", "removed", "added", "mask", "ref_hit", "hit",
          "removed_hit", "added_hit", "ref_first", "first", "ref_div", "div",
          "ref_exit", "exit", "ref_div_removed", "div_added")
FLOW = ("images order_change set_change displaced score_change ref_alarm fixed_alarm alarm "
        "fixed_rescued fixed_lost rescued lost threshold_rescued threshold_lost same_set_alarm_flip same_score_flip "
        "ref_all all_hit ref_any any_hit mask_added mask_removed coverage_change").split()


def config():
    pred = ["R19", *RUNS]
    return dict(name="D89", kind="analysis", program="spatial_bias.py", decision="records/D89.md",
                pred=pred, parents=pred+["S"+r[1:] for r in RUNS], samples=["A", "calibration"],
                pairs=[[a, PARENT] for a in ARMS], reserve_bytes=300_000_000,
                outputs=["summary.json", "audit.json", *(k+".csv" for k in TABLES)],
                code=["paired.py", "one_side.py", "impact.py", "tables.py",
                      "test_spatial_bias.py", "SPATIAL_BIAS.md"])


def registry(st, state):
    cfg = config()
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and state["config"] == cfg
          and state["name"] == "D89", "unexpected study")
    paths = [st.manifest(k) for k in cfg["samples"]]
    check(state["samples"] == {q.stem: st.sha(q) for q in paths}, "split drift")
    roots, receipts, sources, truth = {}, {}, {}, {}
    for tag in cfg["parents"]:
        st.check_stop()
        root, meta, status, files = st.info(tag)
        roots[tag], receipts[tag] = root.name, status["receipt"]
        check(all(meta["samples"][k] == v for k, v in state["samples"].items()), "source split")
        if tag in cfg["pred"]:
            names = (PARENT,) if tag == "R19" else RUNS[tag]
            sources[tag] = [q for q in files if Path(q).name == "predictions.jsonl"]
            check(sources[tag] and set(names) <= set(meta["config"]["arms"])
                  and (tag == "R19" or roots["R19"] in meta["parent_run_ids"]), "prediction source")
        else:
            run = "R"+tag[1:]
            spec = meta["config"]
            check(spec["program"] == "paired.py" and all(
                k in spec["pred"] and roots[k] in meta["parents"] and receipts[k] == meta["receipts"][k]
                for k in ("R19", run)), "score lineage")
            summary = st.get(st.path_for(tag, "out/summary.json"))
            details = st.get(st.path_for(tag, "out/details.json"))
            check(summary["split"] == "A" and (summary["seed"], summary["resamples"]) == (42, 2000)
                  and all([a, PARENT] in summary["design"]["pairs"] for a in RUNS[run]), "score design")
            truth[run] = summary, details
    check(state["parents"] == list(roots.values()) and state["receipts"] == receipts, "receipt drift")
    ids = p.manifests(*paths)
    check(all(r["product"] != "ALL" for r in ids.values()), "aggregate key collision")
    return ids, sources, truth


def read(tag, files, ids, refs, stop):
    from one_side import parse
    arms = (PARENT,) if tag == "R19" else RUNS[tag]
    obs = {}
    for j, row in enumerate(p.records(files)):
        if j % 10000 == 0:
            stop()
        sid, a = row["id"], row["arm"]
        check(sid in ids and row["role"] == ids[sid]["role"], "foreign record")
        if a not in arms:
            check(a not in (*ARMS, PARENT), "arm in wrong source")
            continue
        check((sid, a) not in obs, "duplicate prediction")
        item = parse(row, ids[sid], K)
        v = item.value
        check(row["gate_arm"] == "e17_p_no_mean" and row["steps"] == K and row["x"] is None
              and v.action == {"L": "X_RO_2_FO", "H": "j12_joint"}[v.branch]
              and row["grid"] == [24, 24] and row["n"] == N and row["text_rows"] == 37, "gate or grid")
        # Compare in one_side.compare together with signals, map hashes and visual_hash.
        item.gate = (item.gate, *(row[k] for k in ("ids_hash", "mask_hash", "position_hash_full",
                                                    "merger_sha", "gram_sha")))
        if tag == "R46":
            expected = ("raw", 0., "off") if v.branch == "L" else ("joint", None, "off")
            check(row["parent_arm"] == PARENT and
                  (row["distance_mode"], row["weight"], row["schedule"]) == expected, "R46 operands")
        elif tag != "R19":
            ref = refs[sid, PARENT].value
            signature = hashlib.sha256(np.frombuffer(ref.order, dtype="<u2").astype(np.int64).tobytes())
            check(row["original_sha"] == signature.hexdigest(), "original order mismatch")
            if v.branch == "L":
                if tag == "R27":
                    check(row["source"] == ("off" if a == "r27_zero" else a), "R27 source")
                else:
                    mode = a.split("_", 1)[1]
                    if tag == "R79":
                        check(row["index_mode"] == row["center_mode"] == mode, "R79 mode")
                    else:
                        check(row["method"] == mode, "reference subset")
                    check(row["diagnostic"]["shared"] == (ref.selection & v.selection).bit_count(),
                          "reference overlap")
        obs[sid, a] = item
    check(len(obs) == len(ids)*len(arms), "missing image or arm")
    return obs


def trace(y, x, before, after):
    """Orders validated on input. Return 1-based event steps and original grid IDs."""
    if y == x:
        check(before == after, "unchanged order with changed set")
        return {}
    d = next(i for i, (a, b) in enumerate(zip(y, x, strict=True)) if a != b)
    events = {"ref_div": (d+1, y[d]), "div": (d+1, x[d])}
    if before != after:
        for key, order, other in (("ref_exit", y, after), ("exit", x, before)):
            step = next(i for i, cell in enumerate(order, 1) if not (1 << cell) & other)
            check(step >= d+1, "exit before divergence")
            events[key] = step, order[step-1]
    return events


def region(i):
    return "top2" if i < 48 else ("bottom2" if i >= N-48 else "middle")


def zone_change(diff):
    return ("neither", "top_only", "bottom_only", "both")[int(bool(diff & TOP))+2*bool(diff & BOTTOM)]


def indicators(y, x, before, after, mask, events):
    """Per-image, per-cell indicator maps. The same cell may occur in multiple columns."""
    removed, added = before & ~after, after & ~before
    pos = {k: 1 << cell for k, (_, cell) in events.items()}
    div_y, div_x = pos.get("ref_div", 0), pos.get("div", 0)
    values = (before, after, removed, added, mask, before & mask, after & mask, removed & mask,
              added & mask, 1 << y[0], 1 << x[0], div_y, div_x, pos.get("ref_exit", 0),
              pos.get("exit", 0), div_y & removed, div_x & added)
    raw = b"".join(v.to_bytes(N//8, "little") for v in values)
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little").reshape(len(FIELDS), N)


def event_counts(events, diff, mask):
    if not events:
        return
    changed = int(diff["set_change"])
    check(changed == int("exit" in events), "missing departure")
    delay = min(events["ref_exit"][0], events["exit"][0])-events["div"][0] if changed else 0
    for name, (step, cell) in events.items():
        # Count lag only over paths with a real final-set change.
        yield (name, region(cell), step), dict(
            images=1, set_change=changed, displaced=diff["displaced"],
            lag_sum=delay, immediate=changed*int(delay == 0),
            immediate_displaced=diff["displaced"] if delay == 0 else 0,
            on_mask=int(bool(mask & (1 << cell))),
            **{k: int(diff[k]) for k in ("rescued", "lost", "fixed_rescued", "fixed_lost")})


def axes(matrix):
    g = matrix.reshape(len(FIELDS), SIDE, SIDE)
    row, col = g.sum(2), g.sum(1)
    for dim, data in (("row", row), ("column", col)):
        for i, v in enumerate(data.T):
            yield dim, str(i), SIDE, v
    for name, m in (("top2", row[:, :2]), ("bottom2", row[:, -2:]),
                    ("left2", col[:, :2]), ("right2", col[:, -2:])):
        yield "band", name, 2*SIDE, m.sum(1)


def groups(r):
    ds, prod, role = r["dataset"], r["product"], r["role"]
    yield ds, prod, role, "all"
    yield ds, "ALL", role, "all"
    if role == "A":
        yield ds, "ALL", role, p.label(r)


def heading(key, arm):
    ds, product, role, size = key
    return dict(dataset=ds, product=product, role=role, size=size, candidate=arm, reference=PARENT)


def aggregate(ids, obs, arm, cuts, stop):
    import one_side
    pooled, products, paths, flows = (defaultdict(Counter) for _ in range(4))
    maps = defaultdict(lambda: np.zeros((len(FIELDS), N), dtype=np.int64))
    units = defaultdict(set)
    for j, (sid, r) in enumerate(ids.items()):
        if j % 2500 == 0:
            stop()
        ds, prod = p.product(r)
        key = ds+"/"+prod
        size = "calibration" if r["role"] == "calibration" else p.label(r)
        x, y = obs[sid, arm], obs[sid, PARENT]
        branch = y.value.branch
        d = one_side.compare(r, x, y, cuts[key, arm], cuts[key, PARENT], "L")
        stats = {k: int(d[k]) for k in FLOW}
        stats.update(masks=r["label"], ref_coverage_sum=y.coverage or 0., coverage_sum=x.coverage or 0.,
                     mask_cells=y.value.defect or 0, ref_hit=y.value.hit or 0, hit=x.value.hit or 0,
                     ref_equal=int(d["ref_equal"]), fixed_equal=int(d["fixed_equal"]), equal=int(d["equal"]))
        pooled[ds, arm, PARENT, branch, size].update(stats)
        products[ds, prod, arm, PARENT, branch, size].update(stats)
        keys = list(groups(r))
        before, after = y.value.selection, x.value.selection
        zone = zone_change(before ^ after)
        flow_keys = keys+([(ds, prod, "A", size)] if r["role"] == "A" else [])
        for group in flow_keys:
            for part in (("all", zone) if branch == "L" else ("all",)):
                fkey = (group, branch, part)
                flows[fkey].update(stats)
                units[fkey].add(r["group_id"])
        if branch == "H":
            continue
        mask = sum(1 << i for i in r["target"][0]) if r["label"] else 0
        check(mask.bit_count() == stats["mask_cells"] and mask.bit_length() <= N, "invalid target")
        a, b = (struct.unpack("<192H", o.value.order) for o in (y, x))
        events = trace(a, b, before, after)
        maps_i = indicators(a, b, before, after, mask, events)
        for group in keys:
            maps[group] += maps_i
        for event, counts in event_counts(events, d, mask):
            for group in keys:
                paths[group, event].update(counts)
    return pooled, products, maps, paths, flows, units


def export(arm, maps, paths, flows, units):
    for group, matrix in sorted(maps.items()):
        key = (group, "L", "all")
        d = flows[key]
        n = d["images"]
        total = dict(zip(FIELDS, matrix.sum(1).tolist(), strict=True))
        check(total["ref_selected"] == total["selected"] == K*n
              and total["added"] == total["removed"] == d["displaced"]
              and total["ref_first"] == total["first"] == n
              and total["ref_div"] == total["div"] == d["order_change"]
              and total["ref_exit"] == total["exit"] == d["set_change"]
              and total["mask"] == d["mask_cells"] and total["removed_hit"] == d["mask_removed"]
              and total["added_hit"] == d["mask_added"] and total["hit"] == d["hit"]
              and total["ref_hit"] == d["ref_hit"], "axis conservation")
        for axis, index, width, values in axes(matrix):
            row = dict(zip(FIELDS, values.tolist(), strict=True))
            check(row["selected"]-row["ref_selected"] == row["added"]-row["removed"], "band conservation")
            yield "axes", dict(**heading(group, arm), axis=axis, index=index, images=n, groups=len(units[key]),
                               cells=n*width, available=n*width-row["ref_selected"],
                               changed=row["added"]+row["removed"], **row)
    for (group, (name, zone, step)), counts in sorted(paths.items()):
        yield "paths", dict(**heading(group, arm), event=name, region=zone, step=step, **counts)
    for (group, branch, zone), counts in sorted(flows.items()):
        yield "flows", dict(**heading(group, arm), branch=branch, zone=zone,
                            groups=len(units[group, branch, zone]), **counts)


def analyze(ids, obs, arm, summary, details, stop):
    import impact
    import one_side
    pairs = [(arm, PARENT)]
    records = details["products"]
    check(len(records) == len({p.product(r) for r in records})
          and {p.product(r) for r in records} == {p.product(r) for r in ids.values()}, "product list")
    cuts = impact.thresholds(ids, details, {k: v.value for k, v in obs.items()}, (arm, PARENT))
    pooled, products, maps, paths, flows, units = aggregate(ids, obs, arm, cuts, stop)
    checked = one_side.verify(pooled, summary, pairs)
    for record in records:
        key = p.product(record)
        block = {k: v for k, v in products.items() if k[:2] == key}
        checked += one_side.verify(block, record, pairs, (record["product"],))
    rows = list(one_side.tails(records, products, pairs, cuts))
    yield "checks", checked
    for row in rows:
        yield "thresholds", row
    yield from export(arm, maps, paths, flows, units)


def main(src):
    from contextlib import ExitStack
    import study as st

    state = st.get(src)
    ids, sources, truth = registry(st, state)
    refs = read("R19", sources["R19"], ids, {}, st.check_stop)
    out = src.parent/"out"
    out.mkdir()
    checks, counts, bands = {}, Counter(), []
    with ExitStack() as stack:
        writers = {}
        for run, names in RUNS.items():
            obs = read(run, sources[run], ids, refs, st.check_stop)
            obs.update(refs)
            for arm in names:
                for name, row in analyze(ids, obs, arm, *truth[run], st.check_stop):
                    if name == "checks":
                        checks[arm] = row
                        continue
                    if name not in writers:
                        fh = stack.enter_context((out/(name+".csv")).open("x", newline=""))
                        writers[name] = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
                        writers[name].writeheader()
                    writers[name].writerow(row)
                    counts[name] += 1
                    if (name == "axes" and row["product"] == "ALL" and row["size"] == "all"
                            and row["index"] in ("top2", "bottom2")):
                        bands.append(row)
                print(arm, checks[arm], flush=True)
            del obs
    check(set(writers) == set(TABLES) and tuple(checks) == ARMS, "incomplete reports")
    summary = dict(reference=PARENT, comparisons=checks, images=len(ids), rows=dict(counts), bands=bands)
    p.write(out/"summary.json", summary)
    p.write(out/"audit.json", dict(parents=state["parents"], receipts=state["receipts"],
                                   samples=state["samples"], config_hash=state["config_hash"],
                                   files={q.name: st.sha(q) for q in sorted(out.iterdir())}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

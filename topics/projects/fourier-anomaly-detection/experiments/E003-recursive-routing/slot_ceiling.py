"""D75. Exact slot availability from authenticated R01 identities, with no new search."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import math
import os
from pathlib import Path
import sys

import numpy as np

from paired import check, label, manifests, records


CELLS, CAP, K = 576, 8, 10
STATIC = ("random", "cover", "identity", "direction")
METHODS = ("image_bank", "image_rows", "fixed_bank", "fixed_rows", *STATIC)
PRED = {"R01": ("A192", "merger-only"), "R19": ("c18_p_j",), "R27": ("r27_full1",)}
MODEL = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
SIGNATURE = ("visual_hash", "position_hash_full", "ids_hash", "mask_hash", "n", "text_rows", "grid")
COMMON = ("gate_arm", "branch", "action", "x", "steps", "signals", "maps_sha", "merger_sha", "gram_sha")
SIZES = {"A": ("all", "normal", "tiny", "other", "anomaly"), "calibration": ("all",)}
STRATA = [(role, size, branch, depth) for role in SIZES for size in SIZES[role]
          for branch in ("L", "H", "all") for depth in (K, 1)]


def config():
    return dict(name="D75", kind="analysis", program="slot_ceiling.py", decision="records/D75.md",
                parents=[*PRED, "D71"], pred=list(PRED), samples=["support", "A", "calibration"],
                code=["paired.py", "test_slot_ceiling.py", "SLOT_CEILING.md"],
                cap=CAP, cells=CELLS, neighbors=[K, 1], methods=list(METHODS),
                outputs=["summary.json", "products.csv", "datasets.csv", "audit.json"],
                reserve_bytes=100_000_000)


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def validate_nn(nn, n, cells=CELLS, depth=K):
    check(nn.dtype == np.int64 and nn.shape == (cells, depth)
          and 0 <= nn.min() <= nn.max() < n*cells, "neighbor shape, type or range")
    # Do not sort the original. Its column zero supplies the independent first-neighbor analysis.
    check(np.all(np.diff(np.sort(nn, axis=1), axis=1) > 0), "duplicate row within one query cell")


def ceiling(counts, cells=CELLS, cap=CAP):
    """Return only needed bank sizes and maximal totals. No maximizing indices are constructed."""
    check(counts.ndim == 1 and counts.dtype == np.int64 and cells > 0 and cap > 0
          and len(counts) % cells == 0 and len(counts) >= cells*cap and counts.min() >= 0,
          "invalid frequency vector")
    bank = counts.reshape(-1, cells).sum(axis=1)
    best = lambda x, k: int(np.partition(x, -k)[-k:].sum())
    return (int(np.count_nonzero(bank)), int(np.count_nonzero(counts)),
            best(bank, cap), best(counts, cap*cells))


def votes(nn, n, depth, indices, cells=CELLS, cap=CAP):
    counts = np.bincount(nn[:, :depth].ravel(), minlength=n*cells)
    need_i, need_r, images, rows = ceiling(counts, cells, cap)
    bank = counts.reshape(n, cells).sum(axis=1)
    actual = tuple(int(bank[indices[m]].sum()) for m in STATIC)
    check(max(actual) <= images <= rows <= cells*depth == counts.sum(), "per-image upper bound")
    check((images == cells*depth) == (need_i <= cap)
          and (rows == cells*depth) == (need_r <= cap*cells), "per-image complete coverage")
    return counts, (need_i, need_r, images, rows, *actual)


def product_stats(queries, n, indices, cells=CELLS, cap=CAP, depth=K):
    """One product at a time. Each query is (manifest, original branch, cached nn)."""
    check(n >= cap and set(indices) == set(STATIC), "static donor methods")
    for ids in indices.values():
        check(len(ids) == cap and sorted(set(ids)) == ids and all(type(i) is int and 0 <= i < n for i in ids),
              "invalid donor subset")
    sums, values, groups = {}, defaultdict(list), defaultdict(set)
    for rec, branch, nn in queries:
        role = rec["role"]
        check(role in SIZES and branch in ("L", "H") and (role == "A" or not rec["label"]),
              "query role or branch")
        validate_nn(nn, n, cells, depth)
        sizes = ["all"]
        if role == "A":
            sizes.append(label(rec))
            if rec["label"]:
                sizes.append("anomaly")
        for d in dict.fromkeys((depth, 1)):
            freq, item = votes(nn, n, d, indices, cells, cap)
            for size in sizes:
                for b in (branch, "all"):
                    key = role, size, b, d
                    if key not in sums:
                        sums[key] = np.zeros_like(freq)
                    sums[key] += freq
                    values[key].append(item)
                    groups[key].add(rec["group_id"])
    out = {}
    for key, counts in sums.items():
        v = np.asarray(values[key], dtype=np.int64)
        need_i, need_r, bank, rows = ceiling(counts, cells, cap)
        slots = len(v)*cells*key[-1]
        totals = v.sum(axis=0)
        check(slots == counts.sum() and totals[4:].max() <= bank <= rows <= totals[3] <= slots
              and bank <= totals[2] <= totals[3], "pooled fixed and image ceilings")
        check((bank == slots) == (need_i <= cap) and (rows == slots) == (need_r <= cap*cells),
              "fixed complete coverage")
        out[key] = (len(groups[key]), (need_i, need_r, bank, rows), v)
    return out


def distribution(prefix, values):
    """Nearest-rank percentiles, preserving integer counts even for tiny strata."""
    x = np.sort(values)
    return {f"{prefix}_{name}": int(x[max(0, (len(x)*p+99)//100 - 1)]) if len(x) else None
            for name, p in (("min", 0), ("p05", 5), ("p50", 50), ("p95", 95), ("max", 100))}


def summarize(parts, key, cells=CELLS):
    """Pool disjoint products only after optimizing within each product and stratum."""
    pieces = [p[key] for p in parts if key in p]
    v = np.concatenate([x[2] for x in pieces]) if pieces else np.empty((0, 8), dtype=np.int64)
    fixed = np.array([x[1] for x in pieces], dtype=np.int64).reshape(-1, 4)
    unit = cells * key[-1]
    slots = len(v)*unit
    common = dict(role=key[0], size=key[1], branch=key[2], neighbors=key[3],
                  products=len(pieces), groups=sum(x[0] for x in pieces), images=len(v), slots=slots,
                  fixed_need_images=int(fixed[:, 0].sum()), fixed_need_rows=int(fixed[:, 1].sum()),
                  **distribution("need_images", v[:, 0]), **distribution("need_rows", v[:, 1]))
    for m, method in enumerate(METHODS):
        if method.startswith("fixed"):
            retained = int(fixed[:, m].sum())
            complete = sum(int(x[1][m] == len(x[2])*unit) for x in pieces)
            # Row-frequency ties can change the per-image outcomes of a maximizing fixed set.
            hits = np.empty(0, dtype=np.int64)
        else:
            col = m + 2 if m < 2 else m
            hits = v[:, col]
            retained = int(hits.sum())
            complete = sum(int(np.all(x[2][:, col] == unit)) for x in pieces)
        yield dict(**common, method=method, retained=retained, replaced=slots-retained,
                   retained_rate=retained/slots if slots else None,
                   replaced_rate=(slots-retained)/slots if slots else None,
                   complete_products=complete,
                   complete_images=int(np.count_nonzero(hits == unit)) if len(hits) else None,
                   **distribution("image_replaced", unit-hits))


def tables(stats):
    products, datasets = [], []
    for (ds, name), part in sorted(stats.items()):
        for key in STRATA:
            products.extend(dict(dataset=ds, product=name, **r) for r in summarize([part], key))
    for ds in [*sorted({k[0] for k in stats}), "ALL"]:
        parts = [v for (d, _), v in stats.items() if d == ds or ds == "ALL"]
        for key in STRATA:
            datasets.extend(dict(dataset=ds, product="ALL", **r) for r in summarize(parts, key))
    return products, datasets


def donors(key, support, plan, verified, stamp):
    from control import digest
    ids = [r["id"] for r in support]
    n = len(ids)
    check(n == plan["n"] == len(set(ids)) == (12 if key == "MVTec/toothbrush" else 32)
          and len({r["group_id"] for r in support}) == n
          and all(r["role"] == "support" and not r["label"] and r["official"] == "train" for r in support),
          "wrong support sample")
    check(stamp == plan["stamp"] and verified["revision"] == MODEL and verified["product"] == key
          and verified["fields"]["merger"]["sha"] == plan["merger_sha"]
          and [x["id"] for x in verified["refs"]] == ids and plan["ordered_id_hash"] == digest(ids)
          and [x["image"] for x in verified["refs"]] == [s["sha256"] for s in support],
          "bank, ordering or identity drift")
    check(set(plan["methods"]) == set(STATIC), "wrong D71 methods")
    indices = {}
    for m, data in plan["methods"].items():
        order, subset = data["order"], data["indices"]
        check(all(type(i) is int for i in order) and sorted(order) == list(range(n))
              and subset == sorted(order[:CAP]) and data["ids_sha"] == digest([ids[i] for i in subset]),
              "D71 order or subset drift")
        offsets = np.arange(n*CELLS, dtype=np.int64).reshape(n, CELLS)[subset]
        check(array_sha(offsets) == data["positions_sha"] and data["raw_bytes"] == CAP*CELLS*3584*2,
              "D71 row binding")
        indices[m] = subset
    return verified["files"]["bank.safetensors"]["sha"], indices


def registry(state):
    import study as st
    from runio import grouped, rows
    cfg = config()
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
          all(state["config"][k] == v for k, v in cfg.items() if k not in ("code", "reserve_bytes"))
          and set(cfg["code"]) <= set(state["config"]["code"]), "D75 protocol")
    samples = {k: st.sha(st.manifest(k)) for k in cfg["samples"]}
    check(samples == state["samples"], "sample hash drift")
    data = manifests(st.manifest("A"), st.manifest("calibration"))
    support = rows(["support"])
    check(len(data) == 12221 and len(support) == 844 and not data.keys() & {r["id"] for r in support}
          and {r["sha256"] for r in support}.isdisjoint(r["sha256"] for r in data.values())
          and {r["group_id"] for r in support}.isdisjoint(r["group_id"] for r in data.values()),
          "support or query overlap")
    runs = {t: st.info(t) for t in cfg["parents"]}
    check(state["parents"] == [r[0].name for r in runs.values()]
          and state["receipts"] == {t: r[2]["receipt"] for t, r in runs.items()}, "parent receipt drift")
    for tag, wanted in PRED.items():
        _, frozen, _, paths = runs[tag]
        src = frozen["config"]
        check(src["name"] == tag and src["size"] == 672 and src["model"] == MODEL and not src["audit"]
              and src["k"] == 192 and src["dtype"] == "BF16" and not src["tf32"]
              and set(wanted) <= set(src["arms"]) and src["write_cache"] == (tag == "R01")
              and frozen["samples"] == {r: samples[r] for r in SIZES}
              and paths and all(Path(p).name == "predictions.jsonl" for p in paths), "query source")
    root, r19, r27 = runs["R01"][0], runs["R19"][1], runs["R27"][1]
    check(root.name in r19["parent_run_ids"] and {root.name, runs["R19"][0].name} <= set(r27["parent_run_ids"])
          and r27["config"]["cache_run"] == root.name and r27["config"]["extension"] == "low_prototype"
          and r19["config"]["extension"] == "live_cuts", "R19/R27 lineage")
    review = st.get(root / "review.json")
    stamp = st.sha(root / "cache_index.json")
    check(stamp == review["cache_index"] == review["details"]["cache_index"], "R01 index")
    cache = st.get(root / "cache_index.json")
    check(cache.keys() == data.keys(), "cache coverage")
    d71 = runs["D71"][1]
    src = d71["config"]
    check(d71["samples"] == {"support": samples["support"]} and src["name"] == "D71"
          and src["program"] == "direction_bank.py" and src["seed"] == 42 and src["cap"] == CAP
          and src["neighbors"] == K and src["methods"] == list(STATIC), "D71 specification")
    path = st.path_for("D71", "out/orders.json")
    orders = st.get(path)
    check(st.sha(path) == st.get(st.path_for("D71", "out/summary.json"))["orders_sha"], "orders binding")
    refs, queries = grouped(support), grouped(data.values())
    check(len(orders) == 27 and orders.keys() == refs.keys() == queries.keys(), "product coverage")
    banks = {}
    for key, subset in refs.items():
        verified = st.R / "bank" / key / "verified.json"
        banks[key] = donors(key, subset, orders[key], st.get(verified), st.sha(verified))
    return runs, data, queries, cache, banks, dict(cache_index=stamp, orders=st.sha(path))


def anchors(runs, data, cache):
    """Keep small fingerprints only. Each physical run can have a different shard order."""
    from control import digest
    proof = {sid: {} for sid in data}
    for tag, wanted in PRED.items():
        _, frozen, _, paths = runs[tag]
        arms = frozen["config"]["arms"]
        bits = {a: 1 << i for i, a in enumerate(arms)}
        seen = Counter()
        for row in records(paths):
            sid, a = row["id"], row["arm"]
            check(sid in data and a in bits and not seen[sid] & bits[a], "duplicate or unknown record")
            seen[sid] |= bits[a]
            if a not in wanted:
                continue
            item, ref, dest = data[sid], cache[sid], proof[sid]
            check(row["role"] == item["role"] and ref["id"] == sid and row["k"] == 192 and
                  row["sha256"] == item["sha256"] == ref["image"] and row["n"] == CELLS and
                  row["text_rows"] == 37 and row["grid"] == [24, 24] and
                  ref["signature"] == {k: row[k] for k in SIGNATURE}, "source signature")
            if a == "A192":
                dest["order"] = array_sha(np.asarray(row["order"], np.int64))
            elif a == "merger-only":
                dest["merger"] = row["maps_sha"]
            elif tag == "R19":
                branch = row["branch"]
                check(branch in ("L", "H") and row["gate_arm"] == "e17_p_no_mean"
                      and row["action"] == ("X_RO_2_FO" if branch == "L" else "j12_joint")
                      and row["steps"] == 192 and row["x"] is None and row["merger_sha"] == dest["merger"]
                      and math.isfinite(row["signals"]["gate_value"]), "original gate")
                dest.update(branch=branch, original=array_sha(np.asarray(row["order"], np.int64)),
                            common=digest([row[k] for k in COMMON]))
            else:
                check(row["original_sha"] == dest["original"] and
                      digest([row[k] for k in COMMON]) == dest["common"], "R27 common inputs")
                if dest["branch"] == "L":
                    dest.update(full_nn=row["full_nn"], short_ids=row["short_ids"])
                else:
                    check("full_nn" not in row and dest["original"] ==
                          array_sha(np.asarray(row["order"], np.int64)), "R27 high path")
        check(seen.keys() == data.keys() and set(seen.values()) == {(1 << len(arms))-1}, "record coverage")
    return proof


def cached(item, entry, bank):
    from control import R, sha
    from safetensors import safe_open
    sid = item["id"]
    name = hashlib.sha256(sid.encode("utf-8")).hexdigest()
    path = R / "cache/prompts" / name[:2] / (name + ".safetensors")
    check(entry["id"] == sid and entry["image"] == item["sha256"] and sha(path) == entry["file"],
          "cache file drift")
    with safe_open(path, framework="pt", device="cpu") as f:
        check(f.metadata() == dict(id=sid, bank=bank, model=MODEL), "cache binding")
        return f.get_tensor("a").numpy(), f.get_tensor("nn").numpy()


def verify_cache(a, nn, evidence, indices):
    check(evidence["branch"] in ("L", "H") and a.dtype == np.float32 and a.shape == (CELLS,)
          and 0 <= a.min() <= a.max() <= 2
          and array_sha(a) == evidence["merger"]
          and array_sha(np.argsort(-a, kind="stable")[:192].astype(np.int64)) == evidence["order"],
          "cached merger or A192 drift")
    if evidence["branch"] == "L":
        check(evidence["full_nn"] == array_sha(nn) and evidence["short_ids"] == indices["random"],
              "R27 low identities or random binding")


def write_csv(path, data):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def main(file):
    import study as st
    state = st.get(file)
    runs, data, queries, cache, banks, hashes = registry(state)
    proof = anchors(runs, data, cache)
    counts = Counter()

    def source(items, bank, indices):
        for i, item in enumerate(items):
            if i % 100 == 0:
                st.check_stop()
            sid = item["id"]
            evidence = proof.pop(sid)
            a, nn = cached(item, cache[sid], bank)
            verify_cache(a, nn, evidence, indices)
            branch = evidence["branch"]
            counts[branch] += 1
            yield item, branch, nn

    stats = {}
    for key, items in queries.items():
        bank, indices = banks[key]
        n = 12 if key == "MVTec/toothbrush" else 32
        stats[tuple(key.split("/", 1))] = product_stats(source(items, bank, indices), n, indices)
        print(key, len(items), flush=True)
    check(not proof and counts["L"] == 9299 and sum(counts.values()) == len(data), "branch coverage")
    products, datasets = tables(stats)
    headline = [r for r in datasets if r["size"] == "all" and r["branch"] == "L"]
    for role in SIZES:
        expected = sum(r["role"] == role for r in data.values())
        for depth in (K, 1):
            for method in METHODS:
                group = {r["branch"]: r for r in datasets if r["dataset"] == "ALL" and
                         r["role"] == role and r["size"] == "all" and r["neighbors"] == depth
                         and r["method"] == method}
                check(group["L"]["images"] + group["H"]["images"] == group["all"]["images"] == expected,
                      "branch counts")
                split = group["L"]["retained"] + group["H"]["retained"]
                check(split >= group["all"]["retained"] if method.startswith("fixed") else
                      split == group["all"]["retained"], "pooling bound")
    out = file.parent / "out"
    out.mkdir()
    write_csv(out / "products.csv", products)
    write_csv(out / "datasets.csv", datasets)
    st.put(out / "summary.json", dict(name="D75", images=len(data), products=len(stats), methods=METHODS,
           budget_images=CAP, budget_rows=CAP*CELLS, cells=CELLS, branches=counts, full_nn_r27=counts["L"],
           neighbors=[K, 1], source_hashes=hashes, low=headline, new_forwards=0, searches=0), new=True)
    st.put(out / "audit.json", dict(inputs=state["receipts"], parents=state["parents"], samples=state["samples"],
           hashes=hashes, outputs={p.name: st.sha(p) for p in out.iterdir()}), new=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

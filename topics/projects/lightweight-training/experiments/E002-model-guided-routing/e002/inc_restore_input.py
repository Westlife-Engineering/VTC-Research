"""S10. Enumerate reciprocal, disjoint X masks from the frozen S9 geometry."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import shlex
import sys

from . import inc_isolate_input as iso
from .config import digest
from .inc_account import table
from .inc_fuse import require, sha
from .runlog import write_json

SUPPORTS = iso.SUPPORTS
# Counts from the geometry-only inventory, before S10 inference.
X_GRAPH = dict(pairs=351, covered=266, edges=243, groups=74, products=18,
               equal_edges=78, equal_covered=114, equal_products=14, changed=124)


def graph(parent):
    groups = defaultdict(list)
    for (pid, support), z in sorted(parent.items()):
        if support != "R1" or not z["eligible"]:
            continue
        other = parent[pid, "R2"]
        require(all(z[k] == other[k] for k in ("product", "camera", "batch", "pair_bin",
                                                "pair_code", "truth", "eligible")), "support mismatch")
        groups[z["product"], z["camera"]].append(pid)
    peers = {pid: [] for ids in groups.values() for pid in ids}
    for ids in groups.values():
        for a, b in combinations(ids, 2):
            if set(parent[a, "R1"]["truth"]).isdisjoint(parent[b, "R1"]["truth"]):
                peers[a].append(b)
                peers[b].append(a)
    return peers


def document(z, peer, placebo):
    t = z["truth"]
    blocked = set(t + placebo)
    require(len(blocked) == len(t) + len(placebo) and
            all(type(i) is int and 0 <= i < 36 for i in blocked), "window masks")
    u = [i for i in range(576) if (i // 96) * 6 + (i % 24) // 4 not in blocked]
    require(len(u) == 576 - 16 * len(blocked) and (peer or u == z["readable"]), "readable cells")
    return dict(pair_id=z["pair_id"], support=z["support"], support_id=z["support_id"],
                peer=peer, truth=t, placebo=placebo, readable=u, product=z["product"],
                camera=z["camera"], batch=z["batch"], bin=z["pair_bin"], code=z["pair_code"],
                n_t=len(t), n_p=len(placebo))


def build(parent):
    peers = graph(parent)
    by = {}
    for pid in sorted(peers):
        for s in SUPPORTS:
            z = parent[pid, s]
            docs = [document(z, "", z["placebo"])]
            for peer in sorted(peers[pid]):
                docs.append(document(z, peer, parent[peer, s]["truth"]))
            by[pid, s] = docs
    return by


def inventory(by):
    originals = [docs[0] for (_, s), docs in by.items() if s == "R1"]
    swaps = [d for (_, s), docs in by.items() if s == "R1" for d in docs[1:]]
    equal = [d for d in swaps if d["n_t"] == d["n_p"]]
    return dict(pairs=len(originals), covered=len({d["pair_id"] for d in swaps}),
                edges=len(swaps)//2, groups=len({(d["product"], d["camera"]) for d in swaps}),
                products=len({d["product"] for d in swaps}), equal_edges=len(equal)//2,
                equal_covered=len({d["pair_id"] for d in equal}),
                equal_products=len({d["product"] for d in equal}),
                changed=sum(d["placebo"] != by[d["pair_id"], "R2"][0]["placebo"] for d in originals))


def reports(by):
    degrees, main = [], []
    for (pid, s), docs in by.items():
        a, swaps = docs[0], docs[1:]
        matches = [d["peer"] for d in swaps if d["placebo"] == a["placebo"]]
        distinct = len({tuple(d["placebo"]) for d in swaps})
        degrees.append(dict(pair_id=pid, support=s, product=a["product"], camera=a["camera"],
                            n_t=a["n_t"], degree=len(swaps), equal_degree=sum(
                                d["n_t"] == d["n_p"] for d in swaps),
                            same_as_original=len(matches), matching_peers=json.dumps(matches),
                            duplicate_swaps=len(swaps)-distinct))
    for s in SUPPORTS:
        ds = [d for d in degrees if d["support"] == s]
        for source in ("original", "swap"):
            swap = source == "swap"
            rows = [d for (_, r), docs in by.items() if r == s for d in docs if bool(d["peer"]) == swap]
            sizes = [len(d["readable"]) for d in rows]
            main.append(dict(support=s, source=source, rows=len(rows),
                             pairs=len({d["pair_id"] for d in rows}), edges=len(rows)//2 if swap else 0,
                             products=len({d["product"] for d in rows}),
                             equal=sum(d["n_t"] == d["n_p"] for d in rows),
                             larger_t=sum(d["n_t"] > d["n_p"] for d in rows),
                             smaller_t=sum(d["n_t"] < d["n_p"] for d in rows),
                             same_as_original=sum(d["same_as_original"] for d in ds) if swap else 0,
                             duplicate_swaps=sum(d["duplicate_swaps"] for d in ds) if swap else 0,
                             readable_min=min(sizes), readable_mean=sum(sizes)/len(sizes),
                             readable_max=max(sizes)))
    return {"main.csv": main, "degrees.csv": degrees}


def prepare(root):
    folder = root/"summary/isolate-input"
    inputs = {name: digest(folder/name) for name in ("audit.json", "inputs.jsonl")}
    by = build(iso.index(root))
    require(inputs == {name: digest(folder/name) for name in inputs}, "S9 inputs changed")
    counts = inventory(by)
    require(counts == X_GRAPH, f"X graph changed {counts}")
    data = "".join(json.dumps(d, sort_keys=True, allow_nan=False) + "\n"
                   for docs in by.values() for d in docs).encode()
    meta = dict(module=digest(__file__), manifest=iso.X_MANIFEST, inputs=inputs, graph=counts,
                n=sum(map(len, by.values())), gate=True)
    return by, data, meta


def index(root):
    folder = root/"summary/restore-input"
    audit = json.loads((folder/"audit.json").read_bytes())
    by, expected, meta = prepare(root)
    require(all(audit[k] == v for k, v in meta.items()), "S10 input audit")
    require(audit["sha"] == {name: digest(folder/name) for name in
                             ("inputs.jsonl", "main.csv", "degrees.csv")}, "S10 output hashes")
    require(audit["sha"]["inputs.jsonl"] == sha(expected), "S10 geometry or order mismatch")
    return by


def eligible_ids(root):
    return [pid for pid, s in index(root) if s == "R1"]


def run(root, out):
    root, out = root.resolve(strict=True), out.resolve()
    require(out == root/"summary/restore-input" and not out.exists(), "fresh X restore directory")
    by, data, meta = prepare(root)
    tabs = reports(by)
    out.mkdir()
    (out/"inputs.jsonl").write_bytes(data)
    for name, rows in tabs.items():
        table(out/name, rows)
    write_json(out/"audit.json", dict(meta, command=shlex.join(sys.orig_argv), main=tabs["main.csv"],
               sha={name: digest(out/name) for name in ("inputs.jsonl", *tabs)},
               scope="X S9 eligible pairs only. Empty peer retains the support-specific S9 match. "
                     "Both orientations of every same-product, same-camera disjoint edge use "
                     "the peer's T as P. T and P are 6x6 window indices, U is their 24x24 raster "
                     "complement. Main size counts are directed rows. Degrees include isolates. "
                     "Duplicate swaps count excess copies within pair and support, separately "
                     "from matches to the original. All rows retained."))
    require(index(root) == by, "S10 input reload")
    print(out, meta["graph"], tabs["main.csv"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.out)

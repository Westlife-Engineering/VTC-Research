"""A6 CPU acceptance and scoring. Reconstruct all query rows without loading a model.

The standard coverage column measures the pixels under the 72 positions.
core_coverage uses just H24's 24 real cells. source_coverage is the portion
contributing to any row, including the 552 pooled inputs where applicable.
The 16 support rows use the native worker's digest, checked across repeated
views and against its Global witness when present. No vision tower replay.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import inc_score as scoring
from .cohort import KINDS, read_lines, view_key
from .config import digest
from .features import TAPS
from .inc_backdrop import ARMS, require
from .inc_native import original, same
from .inc_parent import emit
from .runlog import tensor_digest, write_json


def positions(cells, length):
    ref = torch.arange(576).reshape(24, 24)[::6, ::6].flatten()

    def grid(start, idx):
        return start + torch.stack((torch.zeros_like(idx), idx//24, idx%24))

    pos = torch.cat((torch.arange(15).repeat(3, 1), grid(15, ref),
                     torch.tensor([[39, 40]]).repeat(3, 1), grid(41, cells),
                     torch.arange(65, 65+length-105).repeat(3, 1)), dim=1)
    return ref, pos[:, None, :]


def reconstruct(f):
    """Use stable tensor order, independent band bounds and pairwise squared distances."""
    d = f["dev"][TAPS.index(24)].float()
    q = f["z"]
    require(d.shape == (576,) and torch.isfinite(d).all() and q.dtype == torch.bfloat16
            and q.ndim == 2 and len(q) == 576 and torch.isfinite(q).all(), "bad features")
    core = sorted(torch.argsort(d, descending=True, stable=True)[:24].tolist())
    remaining = set(range(576)) - set(core)
    groups = {}
    for start in range(0, 576, 96):
        band = sorted(remaining.intersection(range(start, start+96)), key=lambda j: (j%24, j//24))
        bounds = np.linspace(0, len(band), 9, dtype=int)
        for lo, hi in zip(bounds, bounds[1:]):
            block = band[lo:hi]
            def cost(i):
                return sum((i//24-j//24)**2 + (i%24-j%24)**2 for j in block), i
            groups[min(block, key=cost)] = block
    anchors = sorted(groups)
    blocks = [groups[j] for j in anchors]
    counts = list(map(len, blocks))
    require(len(blocks) == 48 and min(counts) >= 9 and max(counts) <= 12
            and sum(counts) == 552 and set().union(*map(set, blocks)) == remaining, "background partition")
    mean = torch.stack([q[b].float().sum(0)/len(b) for b in blocks])
    real = q[anchors]
    target = torch.linalg.vector_norm(real.double(), dim=1)
    factor = target / torch.linalg.vector_norm(mean.double(), dim=1)
    scaled = (mean.double() * factor[:, None]).bfloat16()
    bg = {"bg.anchor": real, "bg.mean": mean.bfloat16(), "bg.scale": scaled,
          "bg.roll": torch.cat((mean[-19:], mean[:-19])).bfloat16()}
    cells = torch.tensor(sorted(core + anchors))
    common = dict(core=core, anchors=anchors, groups=blocks, counts=counts, query_mode="late24+48",
                  query_cells=cells.tolist(), ref_mode="pool", reference={"source": "pool"})
    expected = {}
    for arm, rows in bg.items():
        norms = torch.linalg.vector_norm(rows.double(), dim=1)
        error = float((norms/target-1).abs().max())
        require(torch.isfinite(norms).all() and (arm != "bg.scale" or error <= .01), "invalid norms")
        output = q[cells].clone()
        output[torch.searchsorted(cells, torch.tensor(anchors))] = rows
        expected[arm] = (dict(common, expression=arm, bg_norms=norms.tolist(), norm_error=error,
                              bg_sha=tensor_digest(rows), roll=19 if arm == "bg.roll" else 0),
                         tensor_digest(output))
    return expected


def verify(row, expected):
    arm, sel, raw = row["arm"], row["selection"], row["input"]
    fields, qsha = expected[arm]
    require(all(sel[k] == value for k, value in fields.items()), "background metadata mismatch")
    cells = torch.tensor(fields["query_cells"])
    anchors, pos = positions(cells, raw["length"])
    require((raw["rows_ref"], raw["rows_query"], raw["length"]-raw["text_tokens"]) == (16, 72, 88)
            and raw["query_index"] == (cells+593).tolist() and sel["ref_anchors"] == anchors.tolist()
            and sel["pos_sha256"] == tensor_digest(pos), "wrong budget or position")
    hashes = sel["row_hashes"]
    require(len(hashes) == 4 and len(hashes[0]) == len(sel["support_z_sha"]) == len(sel["template_sha256"]) == 64
            and hashes[1:] == [tensor_digest(anchors), qsha, tensor_digest(cells)], "row hash mismatch")


def validate_shard(root, src, wave, files, job, manifest):
    cmd, path = job["cmd"], Path(job["run"])
    require(path.resolve() == root/"work"/wave/job["name"] and path == path.resolve()
            and Path(cmd[cmd.index("--pairs")+1]) == path/"pairs.json", "invalid shard")
    log = scoring.load(path/"logs/latest.json")
    require(log["passed"] and log["argv"][-len(cmd):] == cmd and log["stage"] == wave
            and log["name"] == job["name"] and Path(log["log"]).resolve(strict=True).parent == path/"logs",
            "missing or wrong attempt")
    meta_file = path/"provenance/native.json"
    meta = scoring.load(meta_file)
    sup = cmd[cmd.index("--support")+1] if "--support" in cmd else "R1"
    i = cmd.index("--arms")+1
    ids = scoring.load(path/"pairs.json")
    require(meta["module"] == files["e002/inc_native.py"] and meta["routes"] == files["e002/inc_backdrop.py"]
            and meta["pilot"] == files["pilot.json"] and meta["source"] == str(src)
            and meta["manifest"] == manifest == job["data_sha256"]
            and meta["pairs_sha"] == digest(path/"pairs.json") == job["pairs_sha256"]
            and len(ids) == len(set(ids)) == job["n"] and meta["support"] == sup and not meta["shift"]
            and meta["arms"] == cmd[i:i+4] == list(ARMS) and meta["kinds"] == list(KINDS), "shard metadata")
    return path, ids, sup, digest(meta_file)


def audit(root, src, waves, cohort, out):
    data = src/"data"
    manifest = digest(data/"MANIFEST.sha256")
    locked = dict(line.split("  ", 1)[::-1] for line in (data/"MANIFEST.sha256").read_text().splitlines() if line)

    def by_key(name, key):
        require(digest(data/name) == locked[name], "data digest")
        rows = read_lines(data/name)
        lookup = {r[key]: r for r in rows}
        require(len(rows) == len(lookup), "duplicate data key")
        return lookup

    pool = by_key("pairs.jsonl", "pair_id")
    items = by_key("items.jsonl", "view_id")
    questions = by_key("questions.jsonl", "question_id")
    pairs = {pid: pool[pid] for pid in cohort}
    require(len(pairs) == len(cohort) > 0, "invalid cohort")
    preds, geo, stats = defaultdict(dict), defaultdict(dict), {}
    refs, shards, templates, witnesses = {}, {}, {}, {}
    all_ids = {qid for qid, q in questions.items() if q["pair_id"] in pairs}
    cache_index = {}
    accepted = {}
    parent = (src/"answers/main.jsonl").is_file()
    legacy = original(src, set(pairs)) if parent else {}
    for wave in waves:
        queue = scoring.load(root/"config"/(wave+".queue.json"))
        snap = root/"provenance"/wave/"source.json"
        require(queue["stage"] == wave and queue["run"] == str(root)
                and queue["source_hash"] == digest(snap), "wrong wave")
        files = scoring.load(snap)["files"]
        for job in queue["jobs"]:
            cmd = job["cmd"]
            if cmd[0] != "e002.inc_backdrop" or Path(cmd[cmd.index("--source")+1]).resolve() != src:
                continue
            shard, ids, sup, sig = validate_shard(root, src, wave, files, job, manifest)
            require(set(ids) <= pairs.keys(), "unexpected pair")
            if sup not in accepted:
                index = root/"summary"/("direct" if sup == "R1" else "direct2")/"audit.json"
                cache_index[str(index)] = digest(index)
                accepted[sup] = scoring.load(index)["hashes"]
            suffix, variant = ("", "base") if sup == "R1" else (".r2", "r2")
            if parent:
                witness = shard/"acceptance/replay.json"
                w = scoring.load(witness)
                qid = pairs[ids[0]]["normal"]["view_id"]+"::binary"
                require("--witness" in cmd and sup == "R1" and w["passed"] and w["question"] == qid
                        and {"dev", "z"} <= set(w["features_bitwise"]) and same(w["answer"], legacy[qid]),
                        "parent witness mismatch")
                witnesses[qid] = digest(witness)
            pending = {(a, variant, k) for a in ARMS for k in all_ids if questions[k]["pair_id"] in ids}
            filename = shard/"answers/native.jsonl"
            shards[str(filename)] = dict(sha256=digest(filename), rows=len(pending), pairs=len(ids))
            previous = None
            for row in read_lines(filename):
                a, qid, view = row["arm"], row["question_id"], row["view_id"]
                sel, q = row["selection"], questions[qid]
                pid = row["pair_id"]
                key = a, row["variant"], qid
                name = a+suffix
                require(key in pending and list(key) == row["key"] and qid not in preds[name]
                        and row["fingerprint"] == sig and row["asked_id"] == qid
                        and view == q["view_id"] == pairs[pid][q["role"]]["view_id"]
                        and row["support"] == sel["support"] == sup and pid == items[view]["pair_id"],
                        "answer identity")
                pending.remove(key)
                if previous != view:
                    rel = Path("features" if sup == "R1" else "features-r2")/"qwen"/(view_key(view)+".pt")
                    fp = src/rel
                    if not fp.is_file():
                        fp = Path(cmd[cmd.index("--cache")+1]).resolve()/rel
                    sha = digest(fp)
                    require(sha == accepted[sup][str(fp)], "cache differs from direct audit")
                    f = torch.load(fp, weights_only=True, map_location="cpu")
                    require(f["view_id"] == view and f["support"] == sup and tuple(f["taps"]) == TAPS
                            and f["z"].shape == (576, 3584) and f.get("manifest", manifest) == manifest
                            and f.get("image", items[view]["image_sha256"]) == items[view]["image_sha256"], "wrong cache")
                    expected = reconstruct(f)
                    previous = view
                ref = pairs[pid]["support"][sup]
                require((Path(sel["source"]), sel["source_hash"]) == (fp, sha)
                        and sel["support_view_id"] == ref == f["support_view_id"]
                        and f.get("ref_z", sel["support_z_sha"]) == sel["support_z_sha"], "input fingerprint")
                verify(row, expected)
                proof = sel["support_z_sha"], sel["row_hashes"][0]
                require(refs.setdefault(ref, proof) == proof
                        and templates.setdefault(qid, sel["template_sha256"]) == sel["template_sha256"], "reference or prompt changed")
                if parent and pid == ids[0]:
                    require(w["rows"][:2] == sel["row_hashes"][:2], "reference differs from witness")
                preds[name][qid] = dict(scoring.join(row, q), budget=(16, 72),
                                         ref_stats=sel["reference_stats"], q_stats=sel["query_stats"])
                geo[name][view] = sel["query_cells"]
                if q["kind"] == "binary":
                    stats[name, view] = dict(arm=name, pair_id=pid, view_id=view, support=sup,
                                             core=sel["core"], anchors=sel["anchors"], counts=sel["counts"],
                                             mean_norm=float(np.mean(sel["bg_norms"])), max_norm_error=sel["norm_error"],
                                             bg_sha=sel["bg_sha"], query_sha=sel["row_hashes"][2])
            require(not pending, "missing answers")
    require(preds and all(set(p) == all_ids for p in preds.values()), "incomplete cohort or missing jobs")
    reports, products, cases, flips = [], [], {}, []
    for name in sorted(preds):
        report, rows, products_by_class = scoring.metrics(name, preds[name], pairs, items, geo[name])
        for pid, r in rows.items():
            view = pairs[pid]["visible"]["view_id"]
            cov = np.asarray(items[view]["coverage"], float).ravel()
            core = stats[name, view]["core"]
            r["core_coverage"] = float(cov[core].sum()/cov.sum())
            r["source_coverage"] = r["coverage"] if name.startswith("bg.anchor") else 1.
        reports.append(report)
        products.extend(products_by_class)
        cases[name] = rows
    for ref, baseline in cases.items():
        for name, rows in cases.items():
            if name != ref and ref.endswith(".r2") == name.endswith(".r2"):
                flips.extend(dict(reference=ref, arm=name, **r) for r in scoring.compare(baseline, rows))
    tables = dict(main=reports, product=products, cases=[r for rs in cases.values() for r in rs.values()],
                  geometry=list(stats.values()), flips=flips)
    for name, rows in tables.items():
        emit(out/(name+".csv"), rows)
    write_json(out/"audit.json", dict(passed=True, waves=waves, source=str(src), manifest=manifest,
               n=len(pairs), shards=shards, witnesses=witnesses, references=len(refs), arms=sorted(preds),
               cache_index=cache_index, referenced_parent=False,
               rows=sum(map(len, preds.values())), checker=digest(__file__), scorer=digest(scoring.__file__),
               sha={k+".csv": digest(out/(k+".csv")) for k in tables}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "cohort", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--waves", nargs="+", required=True)
    args = parser.parse_args()
    audit(args.root.resolve(), args.source.resolve(), args.waves, scoring.load(args.cohort), args.out)

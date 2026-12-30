"""CPU acceptance and binary scoring of A9 against the A8 endpoints.

The template is rebuilt using the local tokenizer. No model is loaded. The
physical source of a row and its M-RoPE coordinates are checked separately.
Coverage counts unique source cells, including repeated donors only once.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import inc_score, inc_surround as worker
from .cohort import Sample, view_key
from .config import digest, run_dir
from .features import TAPS
from .inc_parent import emit
from .inc_source_swap_check import layout, tokenizer, verify_decode
from .inc_surround import require
from .runlog import tensor_digest, write_json


def load(path):
    return json.loads(path.read_text())


def independent_map(core):
    """Recompute the capped nearest assignment by lexicographic integer sort."""
    ids = np.asarray(core, dtype=np.int64)
    require(ids.shape == (12,) and np.array_equal(ids, np.unique(ids))
            and ids[0] >= 0 and ids[-1] < 576, "core list")
    rest = np.setdiff1d(np.arange(576), ids)
    d2 = ((rest[:, None]//24 - ids//24)**2 + (rest[:, None]%24 - ids%24)**2)
    # Ties follow the flattening order (recipient first, then donor).
    order = np.argsort(d2, axis=None, kind="stable")
    donors = [-1]*576
    free = [47]*12
    for i in ids.tolist():
        donors[i] = i
    recv = rest.tolist()
    for entry in order.tolist():
        k, j = divmod(entry, 12)
        cell = recv[k]
        if donors[cell] < 0 and free[j]:
            donors[cell] = core[j]
            free[j] -= 1
    require(not any(free) and -1 not in donors, "unfilled cells")
    first = [donors.index(i) for i in core]
    inv = sum(first[i] > first[j] for i in range(12) for j in range(i+1, 12))
    radii = [math.hypot(i//24-j//24, i%24-j%24) for i, j in enumerate(donors) if i != j]
    geo = dict(core=core, first_slots=first, first_order=[donors[i] for i in sorted(first)],
               inversions=inv, inversion_rate=inv/66, donor_sha256=tensor_digest(torch.tensor(donors)),
               mean_distance=math.fsum(radii)/len(radii), max_distance=max(radii))
    return donors, geo


def coverage_cells(mode, core):
    return core if mode in ("core12", "cc", "cp") else list(range(576))


def positions(anchors, coords, text_tokens):
    def words(start, size):
        return torch.arange(start, start+size).expand(3, -1)
    def visual(start, order):
        x = torch.as_tensor(order, dtype=torch.int64)
        return torch.stack([torch.zeros_like(x), x//24, x%24]) + start
    return torch.cat([words(0, 15), visual(15, anchors), words(39, 2),
                      visual(41, coords), words(65, text_tokens-17)], dim=1)[:, None, :]


def consensus(dev):
    require(dev.shape == (len(TAPS), 576) and torch.isfinite(dev).all(), "invalid cached deviation")
    def percentile(layer):
        values = dev[TAPS.index(layer)].float().numpy()
        rank = np.empty(576, dtype=np.float32)
        rank[np.argsort(-values, kind="stable")] = np.arange(576, 0, -1)
        return rank / np.float32(576)
    votes = np.sqrt(percentile(16)*percentile(24))
    return sorted(np.argsort(-votes, kind="stable")[:12].tolist())


def physical_inputs(sample, support, pair, q, old):
    view = q["view_id"]
    item, sid = sample.items[view], pair["support"][support]
    file = sample.run.parent/"cache"/("features" if support == "R1" else "features-r2")/"qwen"/(view_key(view)+".pt")
    cache = dict(source=str(file), source_hash=digest(file), support=support, support_view_id=sid)
    qid = q["question_id"]
    for label in worker.PARENTS:
        sel = old[label, qid][0]["selection"]
        require(all(sel[k] == v for k, v in cache.items()), "A8 cache drift")
    f = torch.load(file, map_location="cpu", weights_only=True)
    z = f["z"]
    require(f["view_id"] == view and f["support"] == support and f["support_view_id"] == sid
            and f["manifest"] == sample.manifest_sha256 and f["image"] == item["image_sha256"]
            and tuple(f["taps"]) == TAPS and z.shape == (576, 3584) and z.dtype == torch.bfloat16
            and f["ref_z"] == old["pp.full", qid][0]["selection"]["row_hashes"][0], "wrong cache")
    core = consensus(f["dev"])
    require(core == old["core12.pool", qid][0]["selection"]["query_cells"], "consensus mismatch")
    donors, geo = independent_map(core)
    full = list(range(576))
    sent = z[donors]
    require(int((z != sent).any(1).sum()) == 564, "unchanged donor values")
    sequences = {"p": full, "c": donors, "core12": core}
    hashes = {"p": tensor_digest(z), "c": tensor_digest(sent), "core12": tensor_digest(z[core])}
    return cache, geo, sequences, hashes


def check_lineage(row, prior, replay):
    """Check the exact question, input, generation and source link for both kinds of A8 use."""
    expected = prior is not None and replay
    reused = prior is not None and not replay
    require(row["replay"] is expected and ("reused_from" in row) == reused, "replay flag")
    if prior is None:
        require(row["parent"] is None and row["seconds"] >= 0, "unexpected parent")
        return "new"
    parent, link = prior
    require(row["parent"] == link and all(row[k] == parent[k] for k in (
        "input", "answer", "scores", "margin", "question_id", "support", "body_sha256", "variant",
        "asked_id", "pair_id", "view_id")), "A8 endpoint changed")
    if reused:
        require(row["reused_from"] == parent["key"] and row["seconds"] == 0., "bad A8 reuse")
    return "replays" if replay else "reused"


def check_view(sample, lm, pair, q, sup, rows, old, replay):
    require(set(rows) == set(worker.ARMS), "incomplete arm set")
    cache, geo, seq, hashes = physical_inputs(sample, sup, pair, q, old)
    qid = q["question_id"]
    full, template, full_pos, endpoint = layout(lm, "qwen", q["body"])
    zrows, counts = {}, Counter()
    for arm, row in rows.items():
        mode, ref = arm.split(".")
        value, coord = ("core12", "core12") if mode == "core12" else mode
        anchors = list(range(576)) if ref == "full" else [144*i+6*j for i in range(4) for j in range(4)]
        vi = seq[coord]
        rop = positions(anchors, vi, full["text_tokens"])
        pos_hash = tensor_digest(rop)
        if arm == "pp.full":
            require(pos_hash == full_pos, "dense layout")
        expected = dict(full, rows_ref=len(anchors), rows_query=len(vi), length=rop.size(-1),
                        query_index="all" if len(vi) == 576 else [593+i for i in vi])
        refsel = old["pp."+ref, qid][0]["selection"]
        inputs = [refsel["row_hashes"][0], tensor_digest(torch.tensor(anchors)),
                  hashes[value], tensor_digest(torch.tensor(vi))]
        sel = row["selection"]
        require(row["arm"] == arm and row["support"] == sup and row["question_id"] == row["asked_id"] == qid
                and row["input"] == expected and row["defect_code"] == q["defect_code"]
                and row["small_batch"] == q["small_batch"], "wrong question or length")
        require(sel["geometry"] == geo and sel["ref_mode"] == ref and sel["query_mode"] == mode
                and sel["ref_anchors"] == anchors and sel["content_cells"] == seq[value]
                and sel["query_cells"] == vi and sel["row_hashes"] == inputs
                and sel["pos_sha256"] == pos_hash and sel["template_sha256"] == template
                and sel["endpoint"] == endpoint == int(rop.max()) and sel["expression"] is None
                and sel["reference"] == refsel["reference"] and sel["reference_stats"] == refsel["reference_stats"]
                and all(sel[k] == v for k, v in cache.items()), "wrong physical input")
        if arm in worker.PARENTS:
            original = old[arm, qid][0]["selection"]
            require(original["pos_sha256"] == pos_hash and original["row_hashes"] == inputs
                    and original["template_sha256"] == template, "endpoint hash mismatch")
        counts[check_lineage(row, old.get((arm, qid)), replay)] += 1
        z = verify_decode(row, q, lm)
        z.update(budget=(len(anchors), len(vi)), ref_stats=sel["reference_stats"], q_stats=sel["query_stats"])
        zrows[arm] = z
    summary = dict(support=sup, pair_id=pair["pair_id"], view_id=q["view_id"], role=q["role"],
                   **geo, cache_sha256=cache["source_hash"])
    return zrows, counts, summary


def shard_context(root, wave, job, files, sample):
    shard = Path(job["run"]).resolve(strict=True)
    split, meta_file = shard/"pairs.json", shard/"provenance/surround.json"
    meta, latest = load(meta_file), load(shard/"logs/latest.json")
    support = meta["support"]
    cmd = ["e002.inc_surround", "--source", str(sample.run), "--pairs", str(split),
           "--cache", str(root/"cache"), "--support", support]
    ids = load(split)
    require(shard.parent == root/"work"/wave and job["name"] == shard.name == latest["name"]
            and job["cmd"] == cmd == latest["argv"][-len(cmd):] and latest["passed"] and latest["code"] == 0
            and latest["stage"] == wave and Path(latest["log"]).resolve(strict=True).parent == shard/"logs",
            "wrong job")
    require(support in ("R1", "R2") and len(set(ids)) == len(ids) == job["n"] > 0
            and job["pairs_sha256"] == digest(split) and sample.manifest_sha256 == job["data_sha256"]
            and meta == worker.metadata(sample.run, split, root/"cache", support)
            and all(files[k] == v for k, v in meta["files"].items()), "shard provenance")
    file, fp = shard/"answers/surround.jsonl", digest(meta_file)
    end = json.loads((shard/"logs/timing.jsonl").read_text().splitlines()[-1])
    sha = digest(file)
    require(end["event"] == "end" and end["status"] == "passed" and end["name"] == "inc-surround"
            and end["fingerprint"] == fp and end["notes"]["answers_sha"] == sha
            and end["notes"]["replay_pair"] == ids[0] and end["notes"]["expected"] == 20*len(ids)
            and end["counts"]["previous"] + end["counts"].get("records", 0) == 20*len(ids),
            "worker log mismatch")
    return support, ids, file, fp, sha


def ordered_rows(file, expected, support, fingerprint):
    variant = "base" if support == "R1" else "r2"
    with file.open() as stream:
        for qid in expected:
            rows = {}
            for arm in worker.ARMS:
                raw = next(stream, None)
                require(raw is not None, "missing answer")
                row = json.loads(raw)
                require(row["key"] == [arm, variant, qid] == [row["arm"], row["variant"], row["question_id"]]
                        and row["status"] == "passed" and row["test"] == "inc-surround"
                        and row["fingerprint"] == fingerprint and row["support"] == support, "key mismatch")
                rows[arm] = row
            yield qid, rows
        require(next(stream, None) is None, "extra answers")


def audit(root, wave):
    torch.set_num_threads(1)
    src = root/"dataset"
    sample = Sample(src)
    pool = {p["pair_id"]: p for p in sample.pairs}
    cohort = load(root/"config/all.json")
    require(len(cohort) == len(pool) == 720 and set(cohort) == pool.keys(), "wrong Y cohort")
    pairs = {pid: pool[pid] for pid in cohort}
    config, snap = root/f"config/{wave}.queue.json", root/f"provenance/{wave}/source.json"
    queue, files = load(config), load(snap)["files"]
    require(queue["run"] == str(root) and queue["stage"] == wave and queue["source_hash"] == digest(snap),
            "wrong wave or snapshot")
    lm = tokenizer("qwen")
    seen, scores, geo = defaultdict(set), defaultdict(dict), defaultdict(dict)
    proofs, counts, maps = {}, Counter(), []
    for job in queue["jobs"]:
        sup, ids, file, fp, sha = shard_context(root, wave, job, files, sample)
        require(set(ids) <= pool.keys() and not seen[sup].intersection(ids), "duplicate or foreign pairs")
        seen[sup].update(ids)
        old = worker.parents(root, sup, set(ids), sample.manifest_sha256)
        expected = [pool[i][role]["view_id"]+"::binary" for i in ids for role in ("normal", "visible")]
        for qid, rows in ordered_rows(file, expected, sup, fp):
            q = sample.by_question[qid]
            pid, view = q["pair_id"], q["view_id"]
            zrows, n, entry = check_view(sample, lm, pool[pid], q, sup, rows, old, pid == ids[0])
            maps.append(entry)
            counts.update(n)
            for arm, z in zrows.items():
                name = arm if sup == "R1" else arm+".r2"
                require(qid not in scores[name], "duplicate input")
                scores[name][qid] = z
                geo[name][view] = coverage_cells(arm.split(".")[0], entry["core"])
        proofs[str(file)] = dict(rows=len(expected)*10, sha256=sha, pairs=len(ids), fingerprint=fp)
        print("accepted", job["name"], "pairs", len(ids), flush=True)
    jobs = len(queue["jobs"])
    require(seen == {s: set(pool) for s in ("R1", "R2")} and len(scores) == 20
            and counts == {"new": 17280, "replays": jobs*8, "reused": 11520-jobs*8}, "incomplete wave")
    folder = root/"summary/surround"
    results, summaries, products = [], [], []
    for name, by_q in sorted(scores.items()):
        require(len(by_q) == 1440, "incomplete responses")
        row, cases, prod = inc_score.metrics(name, by_q, pairs, sample.items, geo[name])
        summaries.append(row)
        results.extend(cases.values())
        products.extend(prod)
    tables = {"cases": results, "main": summaries, "product": products, "geometry": maps}
    for name, rows in tables.items():
        emit(folder/(name+".csv"), rows)
    write_json(folder/"audit.json", dict(source=str(src), manifest=sample.manifest_sha256,
               waves=[wave], queue=digest(config), snapshot=digest(snap), shards=proofs,
               n=len(pool), arms=sorted(scores), kinds=["binary"], counts=dict(counts),
               parent_audit=worker.AUDIT, parent_identity=worker.CORNERS,
               cohort=digest(root/"config/all.json"), scorer=digest(inc_score.__file__), checker=digest(__file__),
               coverage="unique source cells", thresholds="pooled batches with held product excluded",
               sha={k+".csv": digest(folder/(k+".csv")) for k in tables}, passed=True))
    print("A9", folder, counts, "pairs", len(pool))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", default="surround01")
    audit(run_dir(), parser.parse_args().wave)

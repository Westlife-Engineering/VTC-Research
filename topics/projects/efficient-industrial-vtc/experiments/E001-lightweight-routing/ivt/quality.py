"""Frozen MMAD predictions. No ground truth is read by any model or selector."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import time

import torch

from .model import Host, tensor_hash
from .route import Arm, Selector
from .spec import FREE, RUNS, SEED, digest, put, sha, stable, verified_image

MANIFEST = RUNS / "mmad/manifest.jsonl"
MANIFEST_SHA = "7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b"
ARMS = (Arm("full"), *(Arm(m, d) for m in (*FREE, "balanced") for d in (3, 8)))
COLUMNS = ("last", "all")
SHARDS = 96


def manifest():
    assert sha(MANIFEST) == MANIFEST_SHA
    with MANIFEST.open() as f:
        data = [json.loads(line) for line in f]
    assert len(data) == len({r["id"] for r in data}) == 8366
    assert sum(len(r["questions"]) for r in data) == 39670
    assert len({q["id"] for r in data for q in r["questions"]}) == 39670
    return data


def public_timing(data):
    """Select before any inference. No filtering on predictions, questions or their lengths."""
    buckets = defaultdict(list)
    for r in data:
        buckets[r["source"], r["category"], r["status"]].append(r)
    assert len(buckets) == 76
    order = lambda r: digest([SEED, "timing", r["id"]])
    selected, spare = [], []
    for rows in buckets.values():
        rows.sort(key=order)
        selected.extend(rows[:2])
        spare.extend(rows[2:])
    assert len(selected) == 152
    return sorted(selected, key=order), sorted(spare, key=order)[:10]


def lock():
    rows = manifest()
    selected, warm = public_timing(rows)
    questions = [q for r in selected for q in r["questions"]]
    record = dict(manifest=MANIFEST_SHA, seed=SEED, shards=SHARDS, arms=[a.name for a in ARMS],
                  projections=COLUMNS, selector_reference_rows=0,
                  query_k=[576, 192, 72], reference_k=576, greedy_limit=8,
                  timing=dict(images=[r["id"] for r in selected], warm_images=[r["id"] for r in warm],
                              questions=len(questions), counts=Counter(q["task"] for q in questions)))
    path = RUNS / "mmad/lock.json"
    if not path.exists():
        put(path, record)
    assert json.loads(path.read_text()) == json.loads(stable(record))
    print(sha(path), len(selected), len(questions), record["timing"]["counts"])


@torch.inference_mode()
def predict(folder, shard):
    assert 0 <= shard < SHARDS
    rows = manifest()[shard::SHARDS]
    expected = [q["id"] for r in rows for q in r["questions"]]
    plan = dict(shard=shard, shards=SHARDS, images=len(rows), questions=len(expected),
                arms=[a.name for a in ARMS], columns=COLUMNS, sha256=MANIFEST_SHA, ids=digest(expected))
    put(folder / "selection.json", plan)
    h = Host()
    routing = Selector([a.method for a in ARMS], h.device)
    seen = []
    t0 = time.perf_counter()
    with ExitStack() as stack:
        outputs = {(arm.name, proj): stack.enter_context(
            gzip.open(folder / f"{proj}-{arm.name}.jsonl.gz", "xt", compresslevel=3))
                   for arm in ARMS for proj in COLUMNS}
        for num, r in enumerate(rows):
            im = verified_image(r["image"], r["sha256"])
            ref = verified_image(r["reference"], r["reference_sha256"])
            order, visual = {}, None
            for seq, q in enumerate(r["questions"]):
                query = q["prompt"]
                labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(q["options"])]
                # No upstream prefix, selected set, or KV is carried across questions.
                check = seq == 0
                p = h.prepare(im, query, reference=ref, check=check)
                assert p.ref_n == len(p.query) == 576 and p.shape == (24, 24)
                opt_ids = h.options(p, labels)
                vhash = tensor_hash(p.query)
                assert visual in (None, vhash)
                visual = vhash
                prompt_hash = tensor_hash(p.inputs)
                for arm in ARMS:
                    keep, info = routing.pick(arm, p, trace=True)
                    first = None
                    for proj in COLUMNS:
                        gen = h.answer(p, keep, proj, limit=8, check=check)
                        row = h.result(p, keep, gen, opt_ids)
                        assert row["k"] == arm.count(576)
                        assert order.setdefault(arm.name, row["selected_sha"]) == row["selected_sha"]
                        if first is None:
                            first = gen[1]
                        else:
                            delta = (first.float() - gen[1].float()).abs()
                            row.update(logit_max_abs=float(delta.max()), changed_logits=int(delta.count_nonzero()))
                        row.update(id=q["id"], image_id=r["id"], projection=proj, arm=arm.name,
                                   reference_id=r["reference_id"], input_hash=prompt_hash,
                                   visual_hash=vhash, route=info)
                        outputs[arm.name, proj].write(stable(row) + "\n")
                seen.append(q["id"])
                del p
            ref.close()
            im.close()
            if num < 2 or (num + 1) % 5 == 0:
                print(stable(dict(images=num + 1, questions=len(seen), total=len(expected),
                                  elapsed=time.perf_counter() - t0, peak=torch.cuda.max_memory_allocated(),
                                  gpu=os.environ["IVT_GPU"])), flush=True)
    assert seen == expected
    put(folder / "summary.json", dict(**plan, wall=time.perf_counter()-t0,
                                      peak=torch.cuda.max_memory_allocated(),
                                      reserved=torch.cuda.max_memory_reserved(),
                                      generations=len(seen)*len(outputs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("shard", type=int, nargs="?")
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    if args.lock:
        lock()
    else:
        predict(args.folder, args.shard)

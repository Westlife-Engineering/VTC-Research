"""Validate non-timed VisionSelector tie data and join every timed repeat by image and query."""
from __future__ import annotations

from collections import Counter
import gzip
import json

import numpy as np

from .audit import revision_sha, tensor_sha
from .estimates import csv_write
from .ledger import verify
from .queue import successful
from .spec import E1, ROOT, RUNS, VERSIONS, digest, read, sha


def verify_boundary(scores, record, k):
    scores = np.asarray(scores, dtype=np.float32)
    assert scores.shape == (576,) and np.isfinite(scores).all()
    order = np.asarray(record["selection_order"])
    assert (order.dtype.kind in "iu" and order.shape == (k,) and 0 <= order.min()
            and order.max() < len(scores) and len(set(order)) == k)
    values = scores[order]
    np.testing.assert_array_equal(values, np.sort(scores)[::-1][:k])
    cut = values[-1]
    assert record["cut"] == cut
    assert int((scores == cut).sum()) == record["boundary_ties"]
    assert int((values == cut).sum()) == record["boundary_selected"]
    assert tensor_sha(sorted(order)) == record["selected_sha"]


def load_replay(images):
    tag = successful("cutoff")["cutoff.audit"]
    folder = RUNS/"jobs"/tag
    req, state = verify(folder)
    assert req["mode"] == "cutoff" and not state["rc"]
    for name in ("ivt/model.py", "ivt/spec.py", "ivt/route.py", "ivt/cutoff.py",
                 "visionselector/__init__.py", "ivt/quality.py", "ivt/timing.py"):
        f = E1/name
        assert sha(folder/"code"/f.relative_to(ROOT)) == revision_sha(req["git"],f) == sha(f)
    status = read(folder/"summary.json")
    assert status["images"] == len(images) == 152 and status["generated"] == 0
    assert status["order"] == digest([r["id"] for r in images])
    records, refs = {}, {}
    with gzip.open(folder/"scores.jsonl.gz","rt") as f:
        for data, line in zip(images, f, strict=True):
            r = json.loads(line)
            assert r["image"] == data["id"] and r["qid"] == data["questions"][0]["id"]
            assert r["reference_sha256"] == data["reference_sha256"]
            assert refs.setdefault(r["reference_sha256"], r["reference_merger"]) == r["reference_merger"]
            assert r["scores"]["vs"] == r["scores"]["vs_fast"]
            for name in VERSIONS:
                for d in (3,8):
                    s = r["methods"][f"{name}-{d}"]
                    verify_boundary(r["scores"][name],s,576//d)
                    if name == "vs_fast":
                        assert s == r["methods"][f"vs-{d}"]
            records[r["image"]] = r
    assert len(records) == 152 and len(refs) == status["refs"]
    return records


def crosscheck(records, candidate, rows):
    assert len(rows) == 2*736
    seen = Counter()
    for row in rows:
        r = records[row["image_id"]]
        assert r["visual_hash"] == row["visual_hash"]
        if row["id"] == r["qid"]:
            assert row["input_hash"] == r["input_hash"]
        assert row["arm"] == candidate
        s = r["methods"][candidate]
        assert row["selected_sha"] == s["selected_sha"]
        assert row["selected"] == sorted(s["selection_order"])
        seen[row["image_id"]] += 1
    assert set(seen) == set(records)


def report(out, records, tested):
    rows = []
    for name in VERSIONS:
        for d in (3,8):
            arm = f"{name}-{d}"
            assert tested[arm] == {"last","all"}
            methods = [v["methods"][arm] for v in records.values()]
            different, repeated, split, errors, overlaps = [], [], [], [], []
            for sample, s in zip(records.values(), methods, strict=True):
                base = sample["methods"][f"vs-{d}"]
                repeated.append(s["boundary_ties"] > 1)
                split.append(s["boundary_ties"] > s["boundary_selected"])
                actual, reference = set(s["selection_order"]), set(base["selection_order"])
                different.append(actual != reference)
                overlaps.append(len(actual & reference)/len(actual | reference))
                scores = sample["scores"]
                errors.append(np.abs(np.subtract(scores[name],scores["vs"])))
            rows.append(dict(arm=arm, images=len(methods), repeated_cutoff=sum(repeated), split_cutoff=sum(split),
                             max_tie_size=max(s["boundary_ties"] for s in methods), changed_set=sum(different),
                             changed_with_split=sum(a and b for a,b in zip(different,split,strict=True)),
                             iou_mean=np.mean(overlaps), iou_min=min(overlaps),
                             mean_score_error=np.mean(errors), max_score_error=np.max(errors),
                             timed_candidate_records_checked=736*2*len(tested[arm])))
    csv_write(out/"cutoffs.csv", rows)

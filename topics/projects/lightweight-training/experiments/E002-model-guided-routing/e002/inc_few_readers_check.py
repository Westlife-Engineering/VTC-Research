"""CPU verification and paired scoring for inc_few_readers.

Replays only check fidelity. All tables use the indexed original core12.pool
endpoint once per question. For X, hit10 and hit5 in main.csv sum the separate
batch decisions. Merged thresholds are retained as merged_hit10 etc.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import torch

from . import inc_few_readers as worker, inc_few_index as indexer, inc_score as score
from .cohort import Sample, read_lines
from .config import digest
from .inc_order_check import positions, validate_answer
from .inc_parent import emit
from .main_table import candidates
from .runlog import tensor_digest, write_json

BASE, load = worker.BASE, worker.read


def verify_trace(row, entry, hashes):
    arm, trace = row["arm"], row["few"]
    g = "high" if arm == BASE else arm.split(".")[1]
    target = list(range(12)) if g == "all" else sorted(entry[g])
    assert trace["offsets"] == target and trace["rows"] == [33+i for i in target]
    assert trace.get("donor") == (entry["donor"] if g == "blind" else None)
    bank = arm.startswith("bank.")
    assert trace["extra_logits_per_head_layer"] == len(target)*(621 if bank else 45)
    if bank:
        sig = (trace["full_hash"], *trace["prefix_sha256"])
        assert len(sig) == 3 and all(len(bytes.fromhex(k)) == 32 for k in sig)
        ref = (row["support"], row["selection"]["support_view_id"])
        assert hashes.setdefault(ref, sig) == sig
    else:
        assert "full_hash" not in trace and "prefix_sha256" not in trace
    values = torch.tensor(trace["layers"], dtype=torch.float64)
    assert trace["columns"] == list(worker.METRICS) and values.shape == (28, 6)
    assert torch.isfinite(values).all() and (values >= 0).all()
    assert (values[:, :2] <= 1.00001).all() and values[:, 2].max() < 2e-5
    assert (values[:, 5] <= len(target)).all() and (values[:, 5].round() == values[:, 5]).all()
    if arm == BASE:
        assert not values[:, 3:].any()
    else:
        assert values[:, 5].any()
        if not bank:
            assert (values[:, 1]+1e-6 >= values[:, 0]).all() and (values[:, 1] > values[:, 0]).any()
    return values


def validate(row, q, sup, entry):
    qid = q["question_id"]
    assert row["support"] == sup and row["variant"] == worker.VARIANT[sup]
    assert row["question_id"] == row["asked_id"] == qid
    assert row["key"] == [row["arm"], row["variant"], qid]
    validate_answer(row, q)
    a, raw, s = row["answer"], row["input"], row["selection"]
    assert a["first_in_candidates"] == (a["first_token"] in candidates(q))
    assert raw["rows_ref"] == 16 and raw["rows_query"] == 12 and raw["length"] == raw["text_tokens"]+28
    assert raw["query_index"] == [593+i for i in entry["cells"]]
    assert s["source"] == entry["feature"] and s["source_hash"] == entry["feature_sha256"]
    assert s["query_cells"] == entry["cells"] and s["support"] == sup
    assert s["ref_anchors"] == [i*24+j for i in range(0,24,6) for j in range(0,24,6)]
    pos = positions(torch.tensor(entry["cells"]), raw["length"]+60)
    assert s["pos_sha256"] == tensor_digest(pos)
    assert a["decode_first"] == (int(pos.max())+1 if a["steps"]>1 else None)
    return score.join(row, q)


def evaluate(name, preds, sample, geo):
    pairs = {p["pair_id"]:p for p in sample.pairs}
    main, cases, products = score.metrics(name, preds, pairs, sample.items, geo)
    batches = sorted(set(p.get("batch", "P") for p in sample.pairs)) if len(pairs) == 360 else ["P"]
    split = []
    if len(pairs) == 360:
        assert batches == ["expand_1", "expand_2"]
    for batch in batches:
        subset = {pid:p for pid,p in pairs.items() if batch == "P" or p["batch"] == batch}
        assert len(subset) == 180
        m, c, p = score.metrics(name, preds, subset, sample.items, geo)
        split.append(dict(m, batch=batch))
        for k,z in c.items():
            cases[k] = dict(z, batch=batch)
    # Keep one pooled row per arm and product. Batch gates are in cases and batch.
    if len(batches)>1:
        for z in products:
            z["gate_scope"]="merged"
    for col in ("hit10", "fp10", "hit5", "fp5"):
        main["merged_"+col] = main[col]
        main[col] = sum(z[col] for z in split)
    return main, split, cases, products


def verify_index(root, args, sample, questions):
    assert args.index.resolve() == root/"config"/("few-v2-"+args.support+".json")
    index = load(args.index)
    worker.verify_index(index, sample, args.source.resolve(), args.support)
    assert index["worker"] == digest(indexer.__file__)
    prior = root/"summary"/("short" if args.cache else "context")/"audit.json"
    assert index["audit"] == digest(prior)
    summary = load(prior)
    assert all(summary["shards"][name]["sha256"] == sha for name, sha in index["files"].items())
    for view, donor in indexer.cycle(sample.items).items():
        assert index["rows"][view]["donor"] == donor
    return index, worker.endpoints(index, questions)


def run(root, stage, out):
    root, out = root.resolve(strict=True), out.resolve()
    assert out.is_relative_to(root/"summary") and not out.exists() and Path(stage).name == stage
    queue, snapshot = root/f"config/{stage}.queue.json", root/f"provenance/{stage}/source.json"
    cfg = load(queue)
    assert cfg["source_hash"] == digest(snapshot) and cfg["run"] == str(root) and cfg["stage"] == stage
    saved = load(snapshot)["files"]
    assert digest(__file__) == saved["e002/inc_few_readers_check.py"]
    jobs = [job for job in cfg["jobs"] if job["cmd"][0] == "e002.inc_few_readers"]
    assert jobs
    base = worker.arguments(jobs[0]["cmd"][1:])
    src = base.source.resolve()
    x = base.cache is not None
    assert src == (root/"dataset" if x else root.parent/"20261229-gpu41-deep")
    assert digest(src/"data/MANIFEST.sha256") == (worker.X_MANIFEST if x else worker.P_MANIFEST)
    sample = Sample(src)
    questions = {q["question_id"]:q for q in sample.questions if q["kind"] in base.kinds}
    seen, hashes, old, indices, proofs, shards = set(), {}, {}, {}, {}, {}
    replay, refs, layers, scores = [], [], defaultdict(list), defaultdict(dict)
    for job in jobs:
        args = worker.arguments(job["cmd"][1:])
        assert args.source.resolve() == src and args.kinds == base.kinds and args.mode == base.mode
        assert (args.cache.resolve() == root/"cache" if x else args.cache is None)
        sup = args.support
        if sup not in indices:
            indices[sup], old[sup] = verify_index(root, args, sample, list(questions.values()))
            proofs[sup] = dict(path=str(args.index), sha256=digest(args.index))
            for qid, raw in old[sup].items():
                q = questions[qid]
                entry = indices[sup]["rows"][q["view_id"]]
                scores[sup, BASE][qid] = validate(raw, q, sup, entry)
                refs.append(dict(arm=BASE, support=sup, question_id=qid, **{
                    k:entry["questions"][q["kind"]][k] for k in ("file","line")}))
        assert digest(args.index) == proofs[sup]["sha256"]
        shard = root/"work"/stage/job["name"]
        assert Path(job["run"]).resolve() == shard and args.pairs.resolve() == shard/"pairs.json"
        ids = load(args.pairs)
        assert len(ids) == len(set(ids)) == job["n"] and digest(args.pairs) == job["pairs_sha256"]
        assert not seen.intersection((sup,p) for p in ids)
        seen.update((sup,p) for p in ids)
        meta_file = shard/"provenance/few.json"
        meta, fp = load(meta_file), digest(meta_file)
        assert meta == worker.metadata(args) and meta["manifest"] == job["data_sha256"]
        assert all(saved[k] == v for k,v in meta["files"].items())
        latest = load(shard/"logs/latest.json")
        assert latest["passed"] and latest["code"] == 0 and latest["name"] == job["name"] and latest["stage"] == stage
        assert latest["argv"][-len(job["cmd"]):] == job["cmd"]
        log = Path(latest["log"])
        assert log.resolve(strict=True).parent == shard/"logs"
        path = shard/"answers/few.jsonl"
        sha, rows = digest(path), read_lines(path)
        keys = worker.expected(ids, sample.by_pair, sup, args.kinds, args.mode)
        assert [tuple(r["key"]) for r in rows] == keys
        timing = shard/"logs/timing.jsonl"
        end = read_lines(timing)[-1]
        assert end["event"] == "end" and end["status"] == "passed" and end["fingerprint"] == fp
        assert end["notes"] == dict(expected=len(keys), answers_sha=sha)
        assert end["counts"]["previous"] + end["counts"].get("generations",0) == len(rows)
        shards[str(path)] = dict(sha256=sha, rows=len(rows), meta=fp, timing=digest(timing),
                                 latest=digest(shard/"logs/latest.json"), log=digest(log))
        for i,r in enumerate(rows, 1):
            assert r["fingerprint"] == fp and r["test"] == "inc-few"
            arm, qid = r["arm"], r["question_id"]
            q, ref = questions[qid], old[sup][qid]
            entry = indices[sup]["rows"][q["view_id"]]
            assert r["input"] == ref["input"] and set(r["selection"]) == set(ref["selection"])
            assert all(r["selection"][k] == v for k,v in ref["selection"].items()
                       if k not in ("reference_stats", "query_stats"))
            pred = validate(r, q, sup, entry)
            layers[sup,arm].append(verify_trace(r, entry, hashes))
            locator = dict(arm=arm, support=sup, question_id=qid, file=str(path), line=i)
            if arm == BASE:
                assert worker.native.same(r,ref)
                replay.append(locator)
            else:
                assert qid not in scores[sup,arm]
                scores[sup,arm][qid] = pred
                refs.append(locator)
    assert seen == {(sup,p["pair_id"]) for sup in indices for p in sample.pairs}
    assert replay and len(hashes) == (0 if base.mode == "odds" else 90*len(indices))
    tables = dict(main=[], batch=[], product=[], cases=[], flips=[], layers=[], replay=replay, questions=refs)
    for sup in sorted(indices):
        groups = {}
        geo = {v:r["cells"] for v,r in indices[sup]["rows"].items()}
        for arm in [BASE]+worker.arms(base.mode):
            name = arm + (".r2" if sup == "R2" else "")
            assert set(scores[sup,arm]) == set(questions)
            main, batches, cases, products = evaluate(name, scores[sup,arm], sample, geo)
            groups[name] = cases
            tables["main"].append(main)
            tables["batch"].extend(batches)
            tables["product"].extend(products)
            tables["cases"].extend(cases.values())
            z = torch.stack(layers[sup,arm])
            for j,t in enumerate(z.transpose(0,1), 1):
                tables["layers"].append(dict(arm=name, layer=j, n=len(t),
                    max_error=float(t[:,2].max()), **dict(zip(worker.METRICS,t.mean(0).tolist()))))
        for ref, left in groups.items():
            for alt, right in groups.items():
                if ref != alt:
                    tables["flips"].extend(dict(reference=ref,arm=alt,**r) for r in score.compare(left,right))
    out.mkdir(parents=True)
    for name, rows in tables.items():
        emit(out/(name+".csv"), rows)
    write_json(out/"audit.json", dict(stage=stage, source=str(src), manifest=sample.manifest_sha256,
        queue=digest(queue), snapshot=digest(snapshot), checker=digest(__file__), scorer=digest(score.__file__),
        indices=proofs, shards=shards, replay=len(replay), borrowed=len(indices)*len(questions),
        n=len(sample.pairs), banks=len(hashes), sha={p.name:digest(p) for p in out.glob("*.csv")}))
    for m in tables["main"]:
        print(*(m[k] for k in ("arm","mean_D","mean_C","within_auc","hits","fp","hit10","fp10","hit5","fp5")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--out", type=Path, required=True)
    run(**vars(p.parse_args()))

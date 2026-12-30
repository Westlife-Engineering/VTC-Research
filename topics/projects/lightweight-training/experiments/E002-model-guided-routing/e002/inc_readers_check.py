"""CPU audit of D6.3. Use archived R9 endpoints for all cases and retain
the first-pair replays separately. Only the first step shares a protocol
between R9 thin and the new 000 replay. No generation is reconstructed.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import torch

from . import inc_readers as worker, inc_score as score
from .cohort import read_lines, view_key
from .config import NO, YES, VISION_END, VISION_START, digest
from .inc_order_check import validate_answer
from .inc_parent import emit
from .inc_prefix_check import positions
from .inc_readers import ARMS, ENDS, MANIFEST, PARENT
from .runlog import tensor_digest, write_json

AUDIT = "8e7ae7ca10e858f0ec387a02003495db32c6e35ff75d359bfd8edcc9c54cd6de"
QUEUE = "3248bf2619b3ad2374c12f3acdd91150cdd5114b18eaa597bc2c074ecf1aa49a"
THIN = [*range(15), *(15+i*24+j for i in range(0,24,3) for j in range(0,24,3)), *range(591,656)]
THIN_SHA = tensor_digest(torch.tensor(THIN))
LAYOUT = dict(A=[591,593], Q=[593,617], T=[617,656], prediction=655,
              markers=[VISION_END, VISION_START, VISION_END])
load = score.load


def cohort(src):
    data = src/"data"
    manifest = data/"MANIFEST.sha256"
    assert digest(manifest) == MANIFEST
    for line in manifest.read_text().splitlines():
        sha, name = line.split("  ", 1)
        assert digest(data/name) == sha
    pairs = {p["pair_id"]: p for p in read_lines(data/"pairs.jsonl")}
    items = {x["view_id"]: x for x in read_lines(data/"items.jsonl")}
    questions = {q["question_id"]: q for q in read_lines(data/"questions.jsonl") if q["kind"] == "binary"}
    assert len(pairs) == 180 and len(items) == len(questions) == 360
    for pid, p in pairs.items():
        for side in ("normal","visible"):
            view = p[side]["view_id"]
            q = questions[view+"::binary"]
            assert q["view_id"] == view and q["pair_id"] == pid and q["role"] == side
    return pairs, items, questions


def feature(src, row, support):
    s = row["selection"]
    path = src/"features/qwen"/(view_key(row["view_id"])+".pt")
    assert str(path) == s["source"] and digest(path) == s["source_hash"]
    x = torch.load(path, map_location="cpu", weights_only=True)
    assert x["view_id"] == row["view_id"] and x["support_view_id"] == s["support_view_id"] == support
    assert x["support"] == s["support"] == "R1" and tuple(x["taps"]) == worker.native.TAPS
    dev = x["dev"][x["taps"].index(24)]
    assert dev.numel() == 576 and torch.isfinite(dev).all()
    cells = torch.argsort(dev, descending=True, stable=True)[:24].sort().values
    ref = torch.arange(576)
    assert s["query_cells"] == cells.tolist() and s["ref_anchors"] == ref.tolist()
    assert s["row_hashes"][1:] == [tensor_digest(z) for z in (ref, x["z"][cells], cells)]
    assert s["pos_sha256"] == tensor_digest(positions(ref, cells))
    assert row["input"] == dict(length=656, rows_query=24, rows_ref=576, stem_tokens=16,
                                option_tokens=0, text_tokens=56, query_index=(593+cells).tolist())


def validate(row, q):
    assert row["status"] == "passed" and row["support"] == "R1" and row["variant"] == "base"
    assert row["question_id"] == row["asked_id"] == q["question_id"]
    assert row["key"] == [row["arm"], "base", q["question_id"]]
    validate_answer(row, q)
    a = row["answer"]
    assert a["first_in_candidates"] == (a["first_token"] in (YES, NO))
    assert a["decode_first"] == (104 if a["steps"] > 1 else None)
    return score.join(row, q)


def endpoints(root, src, pairs, questions, files):
    folder = root/"summary/kv"
    audit = folder/"audit.json"
    queue = root/"config/kv01.queue.json"
    assert digest(audit) == AUDIT and digest(queue) == QUEUE
    accepted = load(audit)
    assert accepted["manifest"] == MANIFEST and digest(folder/"cases.csv") == accepted["sha"]["cases.csv"]
    old = {v:k for k,v in ENDS.items()}
    by = defaultdict(dict)
    signatures = {}
    for job in load(queue)["jobs"]:
        shard = root/"work/kv01"/job["name"]
        assert job["run"] == str(shard) and job["cmd"][2] == str(src)
        path = shard/"answers/native.jsonl"
        proof = accepted["shards"][str(path)]
        assert digest(path) == proof["sha256"] and digest(shard/"pairs.json") == job["pairs_sha256"]
        files[str(path)] = proof
        ids = load(shard/"pairs.json")
        meta = shard/"provenance/native.json"
        assert load(meta)["routes"] == digest(worker.kv.__file__) and load(meta)["manifest"] == MANIFEST
        fp = digest(meta)
        rows = read_lines(path)
        assert len(rows) == proof["rows"]
        for row in rows:
            if row["arm"] not in old:
                continue
            a, qid = old[row["arm"]], row["question_id"]
            assert row["fingerprint"] == fp and row["test"] == "inc-kv" and row["pair_id"] in ids
            assert a not in by[qid]
            worker.kv.check(row)
            validate(row, questions[qid])
            s = row["selection"]
            h = s["kv"]
            support = pairs[row["pair_id"]]["support"]["R1"]
            sig = (h["full_hash"],h["prefix_sha256"],s["row_hashes"][0])
            assert signatures.setdefault(support, sig) == sig
            by[qid][a] = row
    assert set(by) == set(questions) and len(signatures) == 90
    for group in by.values():
        assert set(group) == set(ENDS)
        x, y = group["000"], group["111"]
        feature(src, x, pairs[x["pair_id"]]["support"]["R1"])
        assert x["input"] == y["input"] and all(x["selection"][k] == v
               for k,v in y["selection"].items() if k != "kv")
    return by


def check_trace(arm, trace, steps):
    assert arm in ARMS and trace["widths"] == [591]*28 and trace["suffix"] == 65
    assert trace["steps"] == steps and trace["last_widths"] == [655+steps]*28
    assert trace["thin_columns"] == THIN_SHA and len(trace["changed_vs_thin_full"]) == 28
    for key in ("A_sha256","Q_sha256"):
        assert len(bytes.fromhex(trace[key])) == 32
    counts = torch.tensor(trace["changed_vs_thin_full"])
    assert counts.shape == (28,2,3) and counts.dtype == torch.int64
    for i, size in enumerate((2,24,39)):
        # Each role must agree exactly with the selected branch, and the
        # counterfactual branch must differ on at least one row somewhere.
        expected = int(arm[i])
        assert not counts[:,expected,i].any()
        diff = counts[:,1-expected,i]
        assert (diff >= 0).all() and (diff <= size).all() and diff.any()
    return counts.sum((0,1)).tolist()


def recheck(x, ref):
    assert x["scores"] == ref["scores"] and x["margin"] == ref["margin"]
    a, b = x["answer"], ref["answer"]
    assert a["first_token"] == b["first_token"]
    return dict(arm=x["arm"], question_id=x["question_id"], pair_id=x["pair_id"], role=x["role"],
                endpoint=ref["arm"], first=a["first_token"], margin=x["margin"],
                text=a["text"], endpoint_text=b["text"], ids_changed=int(a["ids"] != b["ids"]),
                library_changed=int(a["library_token"] != b["library_token"]),
                tie_changed=int(a["bf16_tie"] != b["bf16_tie"]))


def verify_new(root, stage, src, questions, data, files):
    queue = root/f"config/{stage}.queue.json"
    snap = root/f"provenance/{stage}/source.json"
    cfg = load(queue)
    assert cfg["run"] == str(root) and cfg["stage"] == stage and digest(snap) == cfg["source_hash"]
    archive = load(snap)["files"]
    assert archive["e002/inc_readers_check.py"] == digest(__file__)
    history, replay, changes, seen = {}, [], [], set()
    shards = [j for j in cfg["jobs"] if j["cmd"][0] == "e002.inc_readers"]
    assert len(shards) == 8
    for job in shards:
        shard = root/"work"/stage/job["name"]
        split = shard/"pairs.json"
        ids = load(split)
        assert len(ids) == len(set(ids)) == job["n"] and not seen.intersection(ids)
        seen.update(ids)
        assert job["run"] == str(shard.resolve()) and digest(split) == job["pairs_sha256"]
        cmd = ["e002.inc_readers", "--source", str(src), "--pairs", str(split)]
        latest = load(shard/"logs/latest.json")
        assert job["cmd"] == latest["argv"][-len(cmd):] == cmd and job["data_sha256"] == MANIFEST
        assert latest["passed"] and latest["code"] == 0 and latest["stage"] == stage and latest["name"] == shard.name
        log = Path(latest["log"])
        assert log.is_file() and log.resolve().parent == shard/"logs"
        meta, path = shard/"provenance/readers.json", shard/"answers/readers.jsonl"
        fp = digest(meta)
        assert load(meta) == worker.metadata(src, split)
        assert all(archive[k] == v for k,v in load(meta)["files"].items())
        timing = shard/"logs/timing.jsonl"
        end = read_lines(timing)[-1]
        sha = digest(path)
        assert end["status"] == "passed" and end["event"] == "end" and end["fingerprint"] == fp
        assert end["notes"] == dict(expected=len(ids)*12+4, answers_sha=sha)
        expected = [(pid, role, arm) for pid in ids for role in ("normal","visible")
                    for arm in ARMS if pid == ids[0] or arm not in ENDS]
        rows = read_lines(path)
        assert [(x["pair_id"],x["role"],x["arm"]) for x in rows] == expected
        assert end["counts"]["previous"]+end["counts"].get("generations",0) == len(rows)
        files[str(path)] = dict(sha256=sha, rows=len(rows), meta=fp, timing=digest(timing),
                                latest=digest(shard/"logs/latest.json"), log=digest(log))
        for row in rows:
            arm, qid = row["arm"], row["question_id"]
            assert row["fingerprint"] == fp and row["test"] == "inc-readers"
            validate(row, questions[qid])
            ref = data[qid]["111"]
            s, h = row["selection"], row["readers"]
            assert row["input"] == ref["input"] and s["layout"] == LAYOUT
            assert all(s[k] == v for k,v in ref["selection"].items() if k != "kv")
            for k in ("full_hash","prefix_sha256"):
                assert h[k] == ref["selection"]["kv"][k]
            a,q,t = check_trace(arm,h,row["answer"]["steps"])
            changes.append(dict(arm=arm, question_id=qid, delta_A=a, delta_Q=q, delta_T=t))
            for key, value in [(("A",s["support_view_id"],arm[0]),h["A_sha256"]),
                               (("Q",qid,arm[:2]),h["Q_sha256"])]:
                assert history.setdefault(key,value) == value, ("causal leak", key)
            if arm in ENDS:
                replay.append(recheck(row,data[qid][arm]))
            else:
                assert arm not in data[qid]
                data[qid][arm] = row
    assert len(seen) == 180 and len(replay) == 32 and len(changes) == 2192
    assert all(set(g) == set(ARMS) for g in data.values())
    return replay, changes, dict(queue=digest(queue), source=digest(snap))


def tables(data, questions, pairs, items):
    reports, case_rows, products, flips = [], {}, [], []
    for arm in ARMS:
        rows = {qid:g[arm] for qid,g in data.items()}
        preds = {qid:score.join(x, questions[qid]) for qid,x in rows.items()}
        geo = {x["view_id"]:x["selection"]["query_cells"] for x in rows.values()}
        main, cases, product = score.metrics(arm,preds,pairs,items,geo)
        assert main["n"] == main["N_binary_n"] == main["V_binary_n"] == len(cases) == 180
        main.update(decode="thin" if arm=="000" else "dense", source=ENDS.get(arm,"readers"))
        for qid, z in preds.items():
            tag = "N_" if z["role"] == "normal" else "V_"
            raw = rows[qid]["answer"]
            cases[z["pair"]].update({tag+k:v for k,v in dict(question_id=qid, text=raw["text"],
                first=z["first"], library=z["library"], strict=z["strict"], period=z["period"],
                invalid=int(z["invalid"]), steps=z["steps"]).items()})
        reports.append(main)
        products.extend(product)
        case_rows[arm] = cases
    for ref in ENDS:
        for arm in ARMS:
            if arm != ref:
                flips.extend(dict(arm=arm, reference=ref, **x) for x in score.compare(case_rows[ref],case_rows[arm]))
    return dict(main=reports, cases=[x for g in case_rows.values() for x in g.values()],
                product=products, flips=flips)


def run(root, stage, out):
    root, out = root.resolve(), out.resolve()
    assert not out.exists() and out.is_relative_to(root/"summary") and Path(stage).name == stage
    src = root.parent/PARENT
    pairs, items, questions = cohort(src)
    files = {}
    data = endpoints(root,src,pairs,questions,files)
    replay, changes, sources = verify_new(root,stage,src,questions,data,files)
    result = tables(data,questions,pairs,items)
    with (root/"summary/kv/cases.csv").open() as stream:
        prior = {(r["arm"],r["pair_id"]): r for r in csv.DictReader(stream)}
    for x in result["cases"]:
        if x["arm"] in ENDS:
            y = prior[ENDS[x["arm"]],x["pair_id"]]
            assert all(x[k] == float(y[k]) for k in ("v","n","D","C","hit10","fp10","hit5","fp5"))
            assert all((x[t+"_binary_pred"] or "") == y[t+"_binary_pred"] for t in ("N","V"))
    out.mkdir(parents=True)
    for name, rows in dict(result,replay=replay,changes=changes).items():
        emit(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(worker=digest(worker.__file__), scorer=digest(score.__file__),
        checker=digest(__file__), shards=files, stage=stage, manifest=MANIFEST, **sources,
        r9_audit=AUDIT, r9_queue=QUEUE, arms=list(ARMS), n=180, generated=2192, replays=len(replay),
        borrowed=720, note="AQT, 1=dense. Endpoints use R9. 000 replays decode dense after token 1, "
        "R9 thin decodes thin. Compare first-token scores and decisions; see replay.csv for sensitivity.",
        sha={p.name:digest(p) for p in out.glob("*.csv")}))
    for x in result["main"]:
        print(*(x[k] for k in ("arm","mean_D","mean_C","within_auc","hits","fp","hit10","fp10")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--out", type=Path, required=True)
    run(**vars(p.parse_args()))

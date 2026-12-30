"""CPU acceptance of an entire inc_cascade wave against full core12.pool and F7.

Checks complete keyed coverage, raw cache tensors at every reached tap, strict
X-only exits, all emitted generations, and actual module entries. A skipped
branch has no generated answer. Timings are instrumentation, not a benchmark.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from .cohort import read_lines, view_key
from .config import digest
from .features import TAPS
from .inc_account import table
from .inc_cascade import ARM, X_INPUTS, X_MANIFEST
from .inc_fuse import cohort, read, sha
from .inc_geom_fuse import restore
from .inc_rank import agree
from .runlog import tensor_digest, write_json
from .scoring import outcome

SUPPORTS = ("R1", "R2")
ORDER = ("g24", "h24", "g16", "h16")
SIDES = {"normal": "n", "visible": "v"}


def load(path, hashes):
    return json.loads(read(path, hashes))


def rows(folder, manifest, hashes, name="cases.csv"):
    meta = load(folder/"audit.json", hashes)
    raw = read(folder/name, hashes)
    assert meta["manifest"] == manifest and sha(raw) == meta.get("sha", meta.get("tables"))[name]
    return csv.DictReader(raw.decode().splitlines())


def rules(folder, pairs, groups, hashes):
    keys = [(s, name) for s in SUPPORTS for name in (ARM, "g16")]
    old, scores = restore(folder, pairs, groups, keys, hashes)
    assert hashes[str(folder/"inputs.csv")] == X_INPUTS
    assert hashes[str(folder.parents[1]/"dataset/data/MANIFEST.sha256")] == X_MANIFEST
    expected = {s:{} for s in SUPPORTS}
    for product in {p["product"] for p in pairs.values()}:
        ids = sorted(i for i, p in old.items() if p["product"] != product)
        assert len(ids) == 340
        for s in SUPPORTS:
            normals = np.array([[scores[s, k][i][1] for k in (ARM, "g16")] for i in ids])
            mean, sd = normals.mean(0), normals.std(0)
            z = ((normals-mean)/sd).sum(-1)
            g = sorted(normals[:, 1])
            med = float((g[169]+g[170])/2)
            keep = normals[:, 1] >= med
            cuts = {}
            for k, values in (("original", z), ("retarget", z[keep])):
                for t, rank in ((10, 34), (5, 17)):
                    cuts[k+"_t"+str(t)] = float(sorted(values, reverse=True)[rank])
            expected[s][product] = dict(means=mean.tolist(), sd=sd.tolist(), g16_median=med,
                n_fit=340, stopped=int((~keep).sum()), fit_sha=sha("\n".join(ids).encode()), cuts=cuts)
    return expected


def controls(root, pairs, groups, manifest, hashes, replay):
    folder = root/"summary/geom-fuse"
    audit = load(folder/"audit.json", hashes)
    assert Path(audit["root"]) == root
    frozen = Path(audit["frozen"]).resolve()
    expected = rules(frozen, pairs, groups, hashes)
    values, decisions, signals, cache = {}, {}, {}, {}
    for r in rows(folder, manifest, hashes):
        if (r["arm"], r["method"], r["policy"]) != (ARM, "m+g16", "frozen"):
            continue
        s, pid = r["support"], r["pair_id"]
        p = pairs[pid]
        assert (s, pid) not in values and r["support_view"] == p["support"][s]
        assert all(r[k] == p[k] for k in ("product", "batch", "camera"))
        rule = expected[s][p["product"]]
        for t in ("t10", "t5"):
            assert float(r[t]) == rule["cuts"]["original_"+t]
        values[s, pid] = r
    assert len(values) == 2*len(pairs)
    for name in ("direct", "direct2", "g7direct1", "g7direct2"):
        f = root/"summary"/name
        meta = load(f/"audit.json", hashes)
        s = meta["support"]
        assert Path(meta["source"]) == root/"dataset"
        assert cache.setdefault(s, meta["hashes"]) == meta["hashes"]
        for r in rows(f, manifest, hashes):
            tag = r["arm"].removesuffix(".r2")
            if tag not in {"qwen."+k+".4" for k in ORDER}:
                continue
            key = (s, r["pair_id"], tag.split(".")[1])
            assert key not in signals and r["arm"].endswith(".r2") == (s=="R2")
            signals[key] = r
    assert len(signals) == 8*len(pairs)
    if replay:
        proof = load(replay/"audit.json", hashes)
        assert Path(proof["root"]) == root and Path(proof["frozen"]) == frozen
        seen = set()
        for r in rows(replay, manifest, hashes, "folds.csv"):
            if r["policy"] != "frozen":
                continue
            key = r["support"], r["product"], r["batch"]
            assert key not in seen
            seen.add(key)
            rule = expected[key[0]][key[1]]
            assert r["fit_sha"] == rule["fit_sha"] and int(r["n_fit"]) == 340
            assert float(r["g16_median"]) == rule["g16_median"]
            for k, v in rule["cuts"].items():
                assert float(r[k.removeprefix("retarget_")]) == v
            for k in ("m", "g16"):
                i = int(k == "g16")
                assert (float(r[k+"_mean"]), float(r[k+"_sd"])) == (rule["means"][i], rule["sd"][i])
        assert seen == {(s,p["product"],p["batch"]) for s in SUPPORTS for p in pairs.values()}
        for r in rows(replay, manifest, hashes):
            if r["policy"] == "frozen" and r["arm"] in ("fixed28", "exit28"):
                k = r["support"], r["view_id"], r["arm"]
                assert k not in decisions
                decisions[k] = r
        assert len(decisions) == 8*len(pairs)
    return frozen, expected, values, signals, cache, decisions


def jobs(root, stage, manifest, hashes, module):
    spec = load(root/f"config/{stage}.queue.json", hashes)
    assert spec["stage"] == stage and spec["run"] == str(root)
    path = root/f"provenance/{stage}/source.json"
    snap = load(path, hashes)
    assert hashes[str(path)] == spec["source_hash"]
    for job in spec["jobs"]:
        cmd, folder = job["cmd"], Path(job["run"])
        if cmd[0] != module:
            continue
        assert folder.resolve() == root/"work"/stage/job["name"]
        assert job["data_sha256"] == manifest and cmd[cmd.index("--source")+1] == str(root/"dataset")
        worker = load(folder/"logs/latest.json", hashes)
        assert worker["passed"] and worker["argv"][-len(cmd):] == cmd and worker["name"] == job["name"]
        assert worker["stage"] == stage and Path(worker["log"]).is_file()
        ids = load(folder/"pairs.json", hashes)
        assert len(ids) == len(set(ids)) == job["n"] and hashes[str(folder/"pairs.json")] == job["pairs_sha256"]
        support = cmd[cmd.index("--support")+1]
        assert support in SUPPORTS
        yield folder, ids, support, snap["files"], cmd


def native(root, stage, manifest, hashes, questions, short):
    proof = load(root/"summary"/short/"audit.json", hashes)
    assert proof["manifest"] == manifest and stage in proof["waves"]
    old = {}
    for folder, ids, support, files, cmd in jobs(root, stage, manifest, hashes, "e002.inc_context"):
        path = folder/"answers/native.jsonl"
        hashes[str(path)] = digest(path)
        assert hashes[str(path)] == proof["shards"][str(path)]["sha256"]
        meta = folder/"provenance/native.json"
        cfg = load(meta, hashes)
        assert cfg["routes"] == files["e002/inc_context.py"] and cfg["support"] == support
        assert ARM in cfg["arms"] and not cfg["shift"] and cfg["manifest"] == manifest
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                if r["arm"] != ARM or r["kind"] not in ("binary","type"):
                    continue
                view, kind = r["view_id"], r["kind"]
                q = questions[view, kind]
                assert r["support"] == support and r["pair_id"] in ids and r["fingerprint"] == hashes[str(meta)]
                assert r["status"] == "passed" and r["body_sha256"] == sha(q["body"].encode())
                assert all(r[k] == q[k] for k in ("pair_id","question_id","truth_letter","truth_semantic","role"))
                key = support, view, kind
                assert key not in old
                old[key] = r
    assert set(old) == {(s,v,k) for s in SUPPORTS for v,k in questions if k in ("binary","type")}
    return old


def match_features(root, folder, r, side, cache, direct, manifest):
    s, pid, view = r["support"], r["pair_id"], r["view_id"]
    name = view_key(view)+".pt"
    path = root/"cache"/("features" if s=="R1" else "features-r2")/"qwen"/name
    assert digest(path) == cache[s][str(path)]
    old = torch.load(path, weights_only=True, map_location="cpu")
    assert old["support_view_id"] == r["support_view"] and old["manifest"] == manifest and tuple(old["taps"]) == TAPS
    assert all(old[k] == r[k] for k in ("support","view_id","image","pixels_sha256"))
    assert old["ref_z"] == r["reference"]["hashes"]["z"]
    raw = folder/"signals"/name
    assert raw == folder/r["tensors"] and digest(raw) == r["sha256"]
    layers = torch.load(raw, weights_only=True, map_location="cpu")
    assert list(layers) == ([16] if r["early"] else [16,24])
    assert set(r["geometry"]) == {k+str(l) for l in layers for k in ("g","h")}
    for layer, fields in layers.items():
        index = TAPS.index(layer)
        for k in ("dev","match_cell","match_sub","top5_pos","top5_cos"):
            a, b = fields[k], old[k][index]
            assert a.dtype == b.dtype and torch.equal(a,b), (s,view,layer,k)
        # The full-path cache records the selected reference subpatch, not
        # the query subpatch index used by top5. Only range-check that index.
        w = fields["worst"]
        assert w.shape == (576,) and w.dtype == torch.long and int(w.min()) >= 0 and int(w.max()) < 4
        for family, x in (("g", 1.-old["top5_cos"][index,:,0]), ("h", old["dev"][index])):
            tag = family+str(layer)
            ref = direct[s,pid,tag]
            cells = np.argsort(-x.numpy(),kind="stable")[:4]
            score = float(x.numpy()[cells].astype(float).mean())
            assert score == float(ref[side])
            assert r["geometry"][tag] == dict(cells=cells.tolist(), score=score, quadrant=ref[side+"_loc"])
    if r["early"]:
        assert r["z"] is None and r["vote"] is None
    else:
        assert tensor_digest(old["z"]) == r["z"]
        proposals = [direct[s,pid,k][side+"_loc"] for k in ORDER]
        assert r["vote"] == max(proposals, key=proposals.count)
    return old, str(path), cache[s][str(path)]


def validate_decision(r, side, rule, case, replay):
    g = float(case["g16_"+side])
    assert g == r["geometry"]["g16"]["score"]
    m, z = float(case["margin_"+side]), float(case[side])
    early = g < rule["g16_median"]
    assert r["early"] == early and r["margin"] == (None if early else m)
    assert r["score"] == (None if early else z)
    flags = {k: not early and z > t for k,t in rule["cuts"].items()}
    assert flags == r["alarms"]
    primary = flags["original_t10"]
    assert r["verdict"] == ("Yes" if primary else "No")
    assert r["quadrant"] == (r["vote"] if primary else None)
    result = {}
    for target in ("10","5"):
        full = int(case[("hit" if side == "v" else "fp")+target])
        assert full == int(z > rule["cuts"]["original_t"+target])
        result["full"+target] = full
        result["lost"+target] = full*int(early)
        for arm, prefix in (("fixed28","original_t"), ("exit28","retarget_t")):
            k = prefix+target
            if replay:
                x = replay[r["support"], r["view_id"], arm]
                assert x["pair_id"] == r["pair_id"] and x["role"] == side.upper()
                assert int(x["call"]) == int(not early) and int(x["hit"+target]) == int(flags[k])
            result[k] = int(flags[k])
    return result


def validate_answers(r, old, cached, path, cached_sha, questions, side, case):
    s, view = r["support"], r["view_id"]
    baseline = old[s,view,"binary"]
    assert baseline["margin"] == float(case["margin_"+side])
    assert baseline["selection"]["source_hash"] == cached_sha and baseline["selection"]["source"] == path
    alert = r["alarms"]["original_t10"]
    type_q, loc_q = questions.get((view, "type")), questions.get((view,"location"))
    need_type = alert and type_q is not None
    kinds = ([] if r["early"] else ["binary"])+(["type"] if need_type else [])
    assert [a["kind"] for a in r["answers"]] == kinds
    lengths = []
    fields = dict(type_available=int(type_q is not None), type_call=int(need_type),
                  type_missing_alarm=int(alert and not type_q), location_available=int(loc_q is not None),
                  located=int(bool(alert and loc_q and r["quadrant"]==loc_q["truth_semantic"])),
                  type_correct=0, joint=0, type_invalid=0, binary_invalid=0, bf16_ties=0,
                  library_changed=0, visual_rows=0, text_rows=0)
    for a in r["answers"]:
        kind = a["kind"]
        base = old[s,view,kind]
        for key in ("question_id","body_sha256","arm","support","variant","input","answer","scores","margin"):
            assert a[key] == base[key], (s,view,kind,key)
        for k,v in a["selection"].items():
            assert v == base["selection"][k], (s,view,kind,k)
        sel = a["selection"]
        assert set(("row_hashes","template_sha256","pos_sha256","ref_anchors","query_cells")) <= sel.keys()
        assert sel["ref_anchors"] == [y*24+x for y in range(0,24,6) for x in range(0,24,6)]
        idx = agree(cached).argsort(descending=True, stable=True)[:12].sort().values
        assert idx.tolist() == sel["query_cells"]
        assert sel["row_hashes"][2:] == [tensor_digest(cached["z"][idx]), tensor_digest(idx)]
        seq, inp = a["answer"], a["input"]
        assert seq["decode_ok"] and seq["steps"] == len(seq["ids"])
        assert inp["rows_query"] == 12 and inp["rows_ref"] == 16 and inp["length"] == inp["text_tokens"]+28
        lengths.extend([inp["length"]]+[1]*(seq["steps"]-1))
        fields["bf16_ties"] += int(seq["bf16_tie"])
        fields["library_changed"] += int(seq["library_token"] != seq["first_token"])
        fields["visual_rows"] += 28
        fields["text_rows"] += inp["text_tokens"]
        result = outcome(questions[view,kind], seq, "first-token")
        fields[kind+"_invalid"] = int(not result["valid"])
        if kind == "binary":
            assert a["scores"]["Yes"]-a["scores"]["No"] == r["margin"]
        else:
            fields["type_correct"] = int(result["correct"])
            fields["joint"] = fields["type_correct"]*fields["located"]
    depth = 16 if r["early"] else 32
    assert r["trace"] == dict(blocks=list(range(1,depth+1)), merger=int(depth==32),
                              text_lengths=lengths, head=len(lengths))
    return dict(fields, generated_tokens=len(lengths), binary_call=int(not r["early"]),
                early=int(r["early"]), full_no_alarm=int(not r["early"] and not alert),
                no_alarm=int(not alert), query_blocks=depth, query_merger=int(depth==32))


def summarize(cases):
    groups = defaultdict(list)
    for r in cases:
        for role in ("all",r["role"]):
            groups[r["support"],role].append(r)
    for (s, role), data in sorted(groups.items()):
        totals = {k:sum(r[k] for r in data) for k,v in data[0].items() if type(v) is int}
        assert totals["early"] + totals["full_no_alarm"] + totals["original_t10"] == len(data)
        assert totals["original_t10"] == totals["type_call"] + totals["type_missing_alarm"]
        assert totals["binary_call"] == totals["query_merger"]
        yield dict(support=s, role=role, views=len(data), unique_supports=len({r["support_view"] for r in data}),
                   **totals, warm=len(data)-totals["cold"], ref_blocks=32*totals["cold"],
                   query_local_searches=len(data)+totals["binary_call"],
                   query_global_searches=len(data)+totals["binary_call"])


def run(root, stage, native_stage, out, replay, short):
    root = root.resolve()
    assert not out.exists()
    hashes, cases, workers = {}, [], []
    data = root/"dataset/data"
    pairs, groups, manifest = cohort(data, hashes)
    raw = read(data/"questions.jsonl", hashes)
    assert sha(raw) == {n:h for h,n in (line.split() for line in (data/"MANIFEST.sha256").read_text().splitlines())}["questions.jsonl"]
    questions = {(q["view_id"],q["kind"]):q for q in map(json.loads,raw.splitlines())}
    assert len(questions) == len(raw.splitlines())
    items = {r["view_id"]:r for r in read_lines(data/"items.jsonl")}
    frozen, calibration, values, direct, cache, decisions = controls(root,pairs,groups,manifest,hashes,replay)
    old = native(root,native_stage,manifest,hashes,questions,short)
    seen, references = set(), {}
    for folder, ids, s, files, cmd in jobs(root,stage,manifest,hashes,"e002.inc_cascade"):
        path = folder/"provenance/cascade.json"
        meta = load(path, hashes)
        assert meta["module"] == files["e002/inc_cascade.py"] and meta["pilot"] == files["pilot.json"]
        assert Path(meta["source"]) == root/"dataset" and meta["manifest"] == manifest and meta["arm"] == ARM
        assert meta["support"] == s and meta["pairs_sha"] == hashes[str(folder/"pairs.json")]
        assert Path(meta["frozen"]) == frozen == Path(cmd[cmd.index("--frozen")+1])
        assert meta["inputs"] == X_INPUTS and meta["rules"] == calibration[s] and tuple(meta["vote_order"]) == ORDER
        expected = [(i,role,pairs[i][role]["view_id"]) for i in ids for role in SIDES]
        records = [json.loads(line) for line in read(folder/"answers/cascade.jsonl",hashes).splitlines()]
        assert [r["view_id"] for r in records] == [v for _,_,v in expected]
        info = {}
        start = len(cases)
        for r,(pid,role,view) in zip(records,expected):
            p, side = pairs[pid], SIDES[role]
            assert r["status"] == "passed" and r["key"] == [s,view] and r["fingerprint"] == hashes[str(path)]
            assert r["pair_id"] == pid and r["support"] == s and r["image"] == items[view]["image_sha256"]
            assert (s,view) not in seen
            seen.add((s,view))
            ref, details = r["support_view"], r["reference"]
            assert ref == p["support"][s] and r["cold"] == (ref not in info)
            assert info.setdefault(ref,details) == details
            assert details["bytes"] == (2*576*4*1280+576*3584)*2
            assert details["trace"] == dict(blocks=list(range(1,33)),merger=1,text_lengths=[],head=0)
            fingerprint = (details["pixels_sha256"],details["hashes"])
            assert references.setdefault((s,ref),fingerprint) == fingerprint
            x, fp, checksum = match_features(root,folder,r,side,cache,direct,manifest)
            case = values[s,pid]
            decision = validate_decision(r,side,calibration[s][p["product"]],case,decisions)
            counts = validate_answers(r,old,x,fp,checksum,questions,side,case)
            cases.append(dict(support=s, pair_id=pid, role=role, view_id=view, product=p["product"],
                              camera=p["camera"], batch=p["batch"], code=p["code"], support_view=ref,
                              job=folder.name, signal_sha=r["sha256"], cache_sha=checksum,
                              cold=int(r["cold"]), ref_bytes=details["bytes"]*int(r["cold"]),
                              **decision, **counts))
        worker = next(r for r in summarize(cases[start:]) if r["role"]=="all")
        log = [json.loads(line) for line in read(folder/"logs/timing.jsonl",hashes).splitlines()]
        end = log[-1]
        assert end["event"] == "end" and end["status"] == "passed" and end["fingerprint"] == hashes[str(path)]
        assert end["notes"]["answers_sha"] == hashes[str(folder/"answers/cascade.jsonl")]
        assert end["counts"]["previous"] == 0, "audit resumed attempts separately"
        for key, field in dict(queries="views",ref_vision="cold",ref_bytes="ref_bytes",early="early",
                query_blocks="query_blocks",binary="binary_call",types="type_call",generated_tokens="generated_tokens").items():
            assert end["counts"].get(key,0) == worker[field]
        workers.append(dict(job=folder.name, **worker))
        print(folder.name, worker["views"], "queries,", worker["early"], "exits", flush=True)
    assert seen == {(s,v) for s in SUPPORTS for v in items}
    main = list(summarize(cases))
    out.mkdir(parents=True,exist_ok=False)
    for name, rows_ in (("cases",cases),("workers",workers),("main",main)):
        table(out/(name+".csv"),rows_)
    write_json(out/"audit.json", dict(root=str(root), manifest=manifest, pairs=len(pairs), stage=stage,
               native_stage=native_stage, replay=str(replay) if replay else None, inputs=hashes, module=digest(__file__),
               sha={p.name:digest(p) for p in out.glob("*.csv")}, command=shlex.join([sys.executable,"-B","-m",
                   "e002.inc_cascade_check",*sys.argv[1:]]), views=len(cases), workers=len(workers),
               checked="All reached local deviations, reference cell/subpatch, top5 position/cosine, top4 cells, "
                       "full merger hashes, packed rows/positions, prompts, generated answers and scores, decisions.",
               limits="Query worst-subpatch ID absent in the old cache, range checked only. No latency comparison. "
                      "Support cache counted once per worker and view. Type runs only for original t10 alarms with a question. "
                      "full_no_alarm counts continued queries below or equal to the original t10 cut."))
    print(out, len(cases), "exact matches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--exit",dest="replay",type=Path)
    parser.add_argument("--stage",default="cascade01")
    parser.add_argument("--native-stage",default="core01")
    parser.add_argument("--short",default="short")
    run(**vars(parser.parse_args()))

"""P R1 only. Verify D6.8 provenance and vote maps before scoring any arm."""
import argparse
from collections import defaultdict
import math
from pathlib import Path

import torch

from . import inc_guided_read as worker, inc_few_readers_check as parent, inc_score as score
from .cohort import Sample, read_lines, view_key
from .config import digest
from .features import TAPS
from .inc_parent import emit
from .runlog import tensor_digest, write_json

load = worker.few.read


def reconstruct(cells, pos):
    """Independent scalar vote oracle in raster order, with repeated pools."""
    assert len(pos) == len(cells) == 12
    def pool(i):
        y, x = divmod(i, 24)
        return (y//6)*4 + (x//6)
    def translate(j):
        y, x = divmod(j, 4)
        return ((y+2)%4)*4 + (x+2)%4
    maps = {s:[[0]*16 for _ in cells] for s in worker.ROUTES}
    for i, (cell, neighbors) in enumerate(zip(cells, pos)):
        assert len(set(neighbors)) == len(neighbors) == 5 and min(neighbors) >= 0 and max(neighbors) < 2304
        maps["geo"][i][pool(cell)] = 5
        for k in neighbors:
            b = pool(k//4)
            maps["match"][i][b] += 1
            maps["roll"][(i+5)%12][b] += 1
            maps["shift"][i][translate(b)] += 1
    return maps


def feature(sample, pair, entry, view, old):
    path = sample.run/"features/qwen"/(view_key(view)+".pt")
    assert str(path) == entry["feature"] and digest(path) == entry["feature_sha256"]
    z = torch.load(path, map_location="cpu", weights_only=True)
    assert z["view_id"] == view and z["support"] == "R1" and tuple(z["taps"]) == TAPS
    assert z["support_view_id"] == pair["support"]["R1"] == old["selection"]["support_view_id"]
    cells = entry["cells"]
    worker.few.groups(worker.few.agree(z), entry)
    assert old["selection"]["row_hashes"][2:] == [tensor_digest(z["z"][cells]), tensor_digest(torch.tensor(cells))]
    k = TAPS.index(16)
    sim = z["top5_cos"][k,cells]
    assert torch.isfinite(sim).all() and (sim.diff(dim=1) <= 0).all()
    assert (sim[:,0] + z["dev"][k,cells] >= 1-5e-5).all()
    pos = z["top5_pos"][k,cells].tolist()
    return reconstruct(cells, pos)


def verify_trace(arm, trace, maps):
    prefix, route = arm.split(".")
    assert trace["rows"] == list(range(33,45)) and trace["extra_logits_per_head_layer"] == 540
    assert trace["odds"] == int(prefix[1:]) and trace["route"] == route
    assert trace["votes"] == maps[route] and trace["columns"] == list(worker.METRICS)
    a = torch.tensor(trace["layers"], dtype=torch.float64)
    assert a.shape == (28, len(worker.METRICS)) and torch.isfinite(a).all() and (a >= 0).all()
    c = dict(zip(worker.METRICS, a.T))
    for name in ("mass_error", "odds_error", "sum_error", "condition_error"):
        assert c[name].max() < 2e-5
    for name in ("nonref_error", "leak", "untouched_error"):
        assert not c[name].any()
    for name in ("p_before", "p_target", "p_after", "tv", "zero_norm"):
        assert c[name].max() <= 1.00001
    assert (c["p_target"]-c["p_after"]).abs().max() < 2e-5
    if trace["odds"] == 1:
        assert torch.equal(c["p_target"], c["p_before"])
    else:
        assert (c["p_target"]+1e-6 >= c["p_before"]).all() and (c["p_target"] > c["p_before"]).any()
    assert c["u_angle_rad"].max() <= math.pi+1e-6
    assert c["rows_changed"].max() <= 12 and torch.equal(c["rows_changed"].round(), c["rows_changed"])
    for name in ("rows_changed", "tv", "u_distance", "bf16_max"):
        assert c[name].any()
    return a


def mismatch(maps, route):
    votes = torch.tensor(maps[route])
    match = torch.tensor(maps["match"])
    diff = (votes-match).abs().sum(1)
    return dict(different_rows=int((diff > 0).sum()), vote_tv=float(diff.double().mean()/10),
                different_columns=int((votes.sum(0) != match.sum(0)).sum()),
                peak_votes=float(votes.max(1).values.double().mean()))


def run(root, stage, out):
    root, out = root.resolve(strict=True), out.resolve()
    assert out.is_relative_to(root/"summary") and not out.exists() and Path(stage).name == stage
    queue, snapshot = root/f"config/{stage}.queue.json", root/f"provenance/{stage}/source.json"
    cfg = load(queue)
    assert cfg["source_hash"] == digest(snapshot) and cfg["run"] == str(root) and cfg["stage"] == stage
    saved = load(snapshot)["files"]
    assert digest(__file__) == saved["e002/inc_guided_read_check.py"]
    assert digest(parent.__file__) == saved["e002/inc_few_readers_check.py"]
    jobs = [j for j in cfg["jobs"] if j["cmd"][0] == "e002.inc_guided_read"]
    assert jobs
    src = root.parent/"20261229-gpu41-deep"
    sample = Sample(src)
    pairs = {p["pair_id"]:p for p in sample.pairs}
    qs = {q["question_id"]:q for q in sample.questions if q["kind"] == "binary"}
    assert len(pairs) == 180 and len(qs) == 360
    idx = root/"config/few-v2-R1.json"
    index, old, locs = worker.prior(root, idx, sample, list(qs.values()))
    seen, proofs, maps = set(), {}, {}
    scores, layers = defaultdict(dict), defaultdict(list)
    geo = {view:r["cells"] for view,r in index["rows"].items()}
    tables = dict(main=[], product=[], cases=[], flips=[], layers=[], mismatches=[],
                  replay=[], questions=list(locs.values()))
    for qid, q in qs.items():
        view = q["view_id"]
        entry = index["rows"][view]
        maps[view] = feature(sample, pairs[q["pair_id"]], entry, view, old[worker.BASE,qid])
        for route in worker.ROUTES:
            tables["mismatches"].append(dict(question_id=qid, route=route, **mismatch(maps[view], route)))
        for arm in worker.OLD:
            scores[arm][qid] = parent.validate(old[arm,qid], q, "R1", entry)
    for job in jobs:
        args = worker.arguments(job["cmd"][1:])
        shard = root/"work"/stage/job["name"]
        assert args.source == src and args.index == idx and Path(job["run"]).resolve() == shard
        assert args.pairs == shard/"pairs.json" and digest(args.pairs) == job["pairs_sha256"]
        ids = load(args.pairs)
        assert len(ids) == len(set(ids)) == job["n"] and ids and not seen.intersection(ids)
        seen.update(ids)
        meta_file = shard/"provenance/guided.json"
        meta, fp = load(meta_file), digest(meta_file)
        assert meta == worker.metadata(args) and meta["manifest"] == job["data_sha256"]
        assert all(saved[k] == v for k,v in meta["files"].items())
        latest = load(shard/"logs/latest.json")
        assert latest["passed"] and latest["code"] == 0 and latest["name"] == job["name"] and latest["stage"] == stage
        assert latest["argv"][-len(job["cmd"]):] == job["cmd"]
        log = Path(latest["log"])
        assert log.resolve(strict=True).parent == shard/"logs"
        path = shard/"answers/guided.jsonl"
        sha, rows = digest(path), read_lines(path)
        keys = worker.expected(ids, pairs)
        assert [tuple(r["key"]) for r in rows] == keys
        timing = shard/"logs/timing.jsonl"
        end = read_lines(timing)[-1]
        assert end["event"] == "end" and end["status"] == "passed" and end["fingerprint"] == fp
        assert end["notes"] == dict(expected=len(keys), answers_sha=sha)
        assert end["counts"]["previous"] + end["counts"].get("generations",0) == len(rows)
        proofs[str(path)] = dict(sha256=sha, rows=len(rows), meta=fp, timing=digest(timing),
                                 latest=digest(shard/"logs/latest.json"), log=digest(log))
        for i, r in enumerate(rows, 1):
            assert r["fingerprint"] == fp and r["test"] == "inc-guided"
            arm, qid = r["arm"], r["question_id"]
            q, ref = qs[qid], old[worker.BASE,qid]
            view = q["view_id"]
            entry = index["rows"][view]
            pred = parent.validate(r, q, "R1", entry)
            assert r["input"] == ref["input"] and set(r["selection"]) == set(ref["selection"])
            assert all(r["selection"][k] == v for k,v in ref["selection"].items()
                       if k not in ("reference_stats", "query_stats"))
            loc = dict(arm=arm, support="R1", question_id=qid, file=str(path), line=i)
            if arm in worker.OLD:
                assert worker.few.native.same(r, old[arm,qid])
                parent.verify_trace(dict(r, few=r["guided"]), entry, {})
                if arm == "odds.all":
                    assert r["guided"] == old[arm,qid]["few"]
                tables["replay"].append(loc)
            else:
                assert qid not in scores[arm]
                layers[arm].append(verify_trace(arm, r["guided"], maps[view]))
                scores[arm][qid] = pred
                tables["questions"].append(loc)
    assert seen == set(pairs) and len(tables["replay"]) == 4*len(jobs)
    groups = {}
    for arm in worker.OLD + worker.NEW:
        assert set(scores[arm]) == set(qs)
        main, cases, products = score.metrics(arm, scores[arm], pairs, sample.items, geo)
        groups[arm] = cases
        tables["main"].append(main)
        tables["product"].extend(products)
        tables["cases"].extend(cases.values())
        if arm in worker.NEW:
            for j, t in enumerate(torch.stack(layers[arm]).transpose(0,1), 1):
                tables["layers"].append(dict(arm=arm, layer=j, n=len(t), max_error=float(t[:,3:9].max()),
                    **dict(zip(worker.METRICS, t.mean(0).tolist()))))
    for ref, left in groups.items():
        for alt, right in groups.items():
            if ref != alt:
                tables["flips"].extend(dict(reference=ref,arm=alt,**r) for r in score.compare(left,right))
    out.mkdir(parents=True)
    for name, rows in tables.items():
        emit(out/(name+".csv"), rows)
    write_json(out/"audit.json", dict(stage=stage, source=str(src), manifest=sample.manifest_sha256,
        queue=digest(queue), snapshot=digest(snapshot), checker=digest(__file__), scorer=digest(score.__file__),
        index=dict(path=str(idx),sha256=digest(idx)), parent=worker.AUDIT, shards=proofs,
        replay=len(tables["replay"]), borrowed=len(locs), generated=len(worker.NEW)*len(qs),
        n=len(pairs), sha={p.name:digest(p) for p in out.glob("*.csv")}))
    for m in tables["main"]:
        print(*(m[k] for k in ("arm","mean_D","mean_C","within_auc","hits","fp","hit10","fp10","hit5","fp5")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--out", type=Path, required=True)
    run(**vars(p.parse_args()))

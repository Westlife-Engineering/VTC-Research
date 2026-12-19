"""Validate attempts before aggregation. First complete healthy pair wins, independent of speed."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import math
import statistics

from common_eff import *
from matrix import (CORES, PARTS, ROUTE, BINS, DECISION, CARDS, REJECT, THERMAL, FIXED, BUDGET,
                    attempts, job, grid)
import timing_health as th
from gatecheck import checked

assert REJECT == th.REJECT and THERMAL == th.THERMAL


def records(path):
    with gzip.open(path,"rt") as fp:
        for line in fp:
            yield json.loads(line)


def verified(path):
    req, result, exit_ = [load(path/name) for name in ("request.json","done.json","exit.json")]
    ready = load(path/"ready.json")
    assert result["request"] == hashfile(path/"request.json") == ready["request"] == exit_["request"]
    assert result["ready"] == hashfile(path/"ready.json")
    assert req["run_id"] == path.name and req["parent"] == U.name
    assert result["uuid"] == ready["uuid"] == req["devices"][str(req["index"])]
    assert req["affinity"] == CORES[req["index"]] == ready["affinity"] == exit_["affinity"]
    assert exit_["exit_code"] == 0 and exit_["pid"] == result["pid"] == ready["pid"]
    assert exit_["start"] <= result["start"] < result["end"] <= exit_["end"]
    assert result["profiler"] == (req["stage"]=="flops")
    file = Path(result["raw"]["path"])
    assert file.parent == path and result["raw"] == ref(file)
    assert ready["model"]["device"] == "cuda:0" and ready["model"]["backend"] == "sdpa"
    assert ready["model"]["parameter_dtype"].keys() == {"torch.bfloat16"}
    assert ready["model"]["n_layers"] == 28 and not ready["model"]["training"]
    assert ready["model"]["tensors"] == 729 and len(ready["model"]["shards"]) == 5
    assert not ready["model"]["matmul_tf32"] and not ready["model"]["cudnn_tf32"]
    return req,result,exit_,ready


def acceptance(paths, stage):
    from gatecheck import read_oracle, exact, proof
    from signals import WIDTH
    import numpy as np
    assert stage in ("accept","smoke")
    schedule = load(checked("schedule.json"))
    gold = read_oracle()
    proofs = {a:{} for a in ARM}
    expected = set()
    extras = set()
    smoke = stage=="smoke"
    wanted = schedule["dev"] if smoke else schedule["cohort"]+schedule["extra"]
    for sid in wanted:
        for a in schedule["checks"][sid]:
            expected.add((sid,a,0))
            if (smoke and sid==wanted[0] and a in ("D",PRIMARY)) or (not smoke and sid==schedule["fixed"]):
                expected.update((sid,a,n) for n in FIXED[1:])
    product = load(checked("products.json"))
    items = {s["id"]:s for d in DS for s in load(R/"inputs"/(d+".json")) if s["id"] in wanted}
    runs, rows, by_len = [], set(), defaultdict(list)
    tested = Counter()
    for path in paths:
        req,done,end,ready = verified(path)
        assert req["stage"] == stage
        assert not smoke or len(done["negative"]) == 2
        assert not smoke or {v["changed"] for v in done["negative"]} == {"position","selection"}
        runs.append(dict(run=path.name, raw=done["raw"], receipt=ref(path/"done.json"),
                         gpu=req["index"], pid=end["pid"], gpu_h=end["gpu_h"]))
        for row in records(done["raw"]["path"]):
            sid, a, n = key = (row["id"], row["method"], row["fixed"])
            assert row["before"]["pids"] == row["after"]["pids"] == [end["pid"]]
            s = items[sid]
            category = s["source"]+"/"+s["category"]
            cut = product[category]["cuts"][a]
            trace = row["path"] == "trace"
            if a != "D":
                row["order"] = np.array(row["order"],dtype=np.int64)
            assert exact(row,gold[sid],a,n,cut,set(ready["model"]["eos"]),trace) == row["alarm"]
            assert proof(row,s,a,n,cut) == row["proof"]
            if not trace:
                assert smoke and row["path"] in ("main","segments")
                extras.add((a,row["path"]))
                continue
            assert key not in rows and row["forward_counts"] == [1]*29
            assert row["prompt_kv"]["bytes"] == row["trace"]["kv_bytes"]
            assert row["final_kv"]["bytes"] == 57344*(row["prompt_kv"]["shape"][2]+row["nt"]-1)
            rows.add(key)
            proofs[a].setdefault(sid,{})[str(n)] = row["proof"]
            tested[a, row["route"]["action"]] += 1
            by_len[n].append(row["elapsed"])
    assert rows == expected
    if smoke:
        assert extras == {(a,p) for a in ("D",PRIMARY) for p in ("main","segments")}
    else:
        assert len(rows) >= 565 and all(set(proofs[a][schedule["fixed"]]) == {"0","1","16","64"} for a in ARM)
        from signals import POLICIES
        for a in ARM:
            assert set(POLICIES[a]["actions"]) == {k for (m,k) in tested if m==a}
    return dict(stage=stage, sources=runs, status="accepted", n=len(rows), images=len(wanted),
                proofs=proofs, max_s={str(n):max(v) for n,v in by_len.items()}, extra_dry_runs=len(extras),
                actions={a:{k:v for (m,k),v in tested.items() if m==a} for a in ARM})


def flags(series, pid):
    problems = []
    if any(x["pids"] != [pid] or x.get("initial_pids", [pid]) != [pid] for x in series):
        problems.append("occupancy")
    if any(x["reasons"] & REJECT for x in series):
        problems.append("instant")
    return problems


def audit_row(row, req, done, proofs, fields):
    a,sid,n,nt = row["arm"],row["id"],row["fixed"],row["nt"]
    assert row["proof"] == proofs[a][sid][str(n)]
    assert nt == len(row["generated_ids"]) and nt>0 and (nt==n if n else nt<=32)
    assert row["first_id"] == row["generated_ids"][0]
    assert row["s"] == row["yes"]-row["no"] and math.isfinite(row["s"])
    assert row["gpu"] == done["uuid"] and row["pid"] == done["pid"] and row["scale"] == "7B"
    assert done["start"] <= row["before"]["utc"] <= row["after"]["utc"] <= done["end"]
    assert row["rows"] == (613 if a=="D" else 229)
    for k,size in (("prompt_kv",row["rows"]),("final_kv",row["rows"]+nt-1)):
        assert row[k] == dict(layers=28, shape=[1,4,size,128], device="cuda:0", dtype="bfloat16", bytes=57344*size)
    assert row["peak"] <= row["reserved"] and row["temporary"] == row["peak"] - row["start_alloc"]
    assert row["nvml"] == max(row[k]["memory"] for k in ("before","after"))
    route = row["route"]
    assert route["steps"] == sum(route["tracks"].values())
    target = row["source"]+"/"+row["category"]
    library = fields[target]["fields"]
    sent = 0 if a=="D" else sum(m["bytes"] for k,m in library.items()
                               if k!="window3" or route["action"]=="A5_side_3")
    assert sent == route["bank_bytes"]
    w = row["ns"]
    assert w["start"] < w["first"] < w["candidates"] <= w["last"] < w["end"]
    for k,v in (("ttft","first"),("decision","candidates"),("e2e","end")):
        assert row[k] == (w[v]-w["start"])*1.e-6
    assert row["tpot"] == ((w["last"]-w["first"])*1.e-6/(nt-1) if nt>1 else None)
    if req["stage"] == "main":
        assert set(w) == {"start","first","last","candidates","end"}
        assert "wall_parts" not in row and "event_parts" not in row
    else:
        assert w["prefill_b"] <= w["projection_a"] < w["projection_b"] < w["first"]
        assert ("routing_a" in w) == (a!="D")
        assert ("dual_fr_a" in w) == ("dual_fo_a" in w) == (route["steps"]>192)
        assert ("single_a" in w) == (route["steps"]==192)
        if a!="D":
            assert w["prefill_a"] < w["routing_a"] < w["routing_b"] < w["prefill_b"]
        for kind in ("wall_parts","event_parts"):
            parts = row[kind]
            assert all(math.isfinite(x) for x in parts.values())
            assert abs(parts["score"]+parts["decode"]-parts["step1_to_end"]) < .005
            assert abs(sum(parts[k] for k in PARTS)-parts["e2e"]) < .005
            assert abs(sum(parts[k] for k in ROUTE)-parts["routing"]) < 1.e-6
            if kind == "wall_parts":
                assert all(abs(parts[k]-row[k]) < 1.e-6 for k in ("ttft","e2e","decision"))


def review(path):
    req,done,end,ready = verified(path)
    assert req["stage"] in ("main","segments")
    t = req["job"]
    rows = list(records(done["raw"]["path"]))
    assert t == job(t["labels"][1], req["stage"], t["lengths"])
    assert th.verify_order(t,rows,req["stage"],load(TIMER)["real"]) == t["lengths"]
    assert len(rows) == done["n"] and done["accepted"] == hashfile(req["acceptance"]["path"])
    proofs = load(req["acceptance"]["path"])["proofs"]
    stock = load(U/"assets.json")["banks"]
    for r in rows:
        audit_row(r,req,done,proofs,stock)
    deltas = {k:done["counters_after"][k] - done["counters_before"][k] for k in (*THERMAL, "sw_power_cap")}
    assert min(deltas.values()) >= 0
    alerts = ["counter"] if sum(deltas[k] for k in THERMAL) else []
    polls = [json.loads(r) for r in (path/"poll.jsonl").read_text().splitlines()]
    assert end["poll"] == ref(path/"poll.jsonl")
    all_polls = [r for r in polls if done["start"] <= r["utc"] <= done["end"]]
    if not all_polls or max(b["utc"]-a["utc"] for a,b in zip([dict(utc=done["start"])]+all_polls,
                       all_polls+[dict(utc=done["end"])])) > 6.05:
        alerts.append("poll_gap")
    output = []
    for length in t["lengths"]:
        target = [r for r in rows if r["fixed"] == length]
        endpoints = [r[k] for r in target for k in ("before","after")]
        sub = [p for p in all_polls if endpoints[0]["utc"] <= p["utc"] <= endpoints[-1]["utc"]]
        selected = endpoints+sub
        reasons = alerts + flags(selected,done["pid"])
        if not sub:
            reasons.append("missing_poll")
        if any(p["uuid"] != done["uuid"] for p in sub):
            reasons.append("uuid_change")
        if any(r[k][str(req["index"])] != [done["pid"]] for r in target for k in ("peers_start","peers_end")):
            reasons.append("peers")
        output.append(dict(run=path.name, parent=req["retry_of"], method=t["labels"][1], stage=req["stage"],
            fixed=length, attempt=req["rounds"][str(length)], card=req["index"], uuid=done["uuid"], pid=done["pid"],
            start=endpoints[0]["utc"], end=endpoints[-1]["utc"], rows=len(target), warm=sum(r["warm"] for r in target),
            polls=len(sub), flags=sum(bool(x["reasons"] & REJECT) for x in selected),
            sw_cap_samples=sum(bool(x["reasons"] & 4) for x in selected),
            max_temp=max(r["temperature"] for r in selected), min_sm=min(r["sm"] for r in selected),
            max_sm=max(r["sm"] for r in selected), max_load=max(r["load1"] for r in selected),
            job_counter_us=deltas, codes=dict(Counter(str(x["reasons"]) for x in selected)),
            status="rejected" if reasons else "accepted", reason=",".join(reasons), raw=done["raw"]))
    return output


def decisions(stage=None):
    by = defaultdict(list)
    for path in attempts(U):
        req = load(path/"request.json")
        if req["stage"] not in ("main","segments") or (stage and req["stage"] != stage):
            continue
        assert (path/"health.json").is_file(), path
        for rec in load(path/"health.json")["decisions"]:
            key = (rec["method"],rec["stage"],rec["fixed"])
            assert not any(x["status"]=="accepted" for x in by[key])
            assert rec["attempt"] == 1+len(by[key]) <= 3
            by[key].append(rec)
    return by

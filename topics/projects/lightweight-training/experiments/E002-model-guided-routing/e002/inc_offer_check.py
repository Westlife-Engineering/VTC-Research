"""M10 CPU acceptance. Reconstruct T5 decisions and match actual T8 replies before scoring c."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import re
import shlex
import sys

import numpy as np

from . import inc_cascade_check as c, inc_hot_check as t8, inc_offer as worker
from . import inc_shared_check as qa, scoring
from .config import digest, load_pilot
from .inc_account import table, verify_source
from .inc_fuse import cohort, read, require, sha
from .inc_hot import calibrate, version
from .inc_source_swap_check import tokenizer
from .main_table import candidates
from .runlog import write_json

CHOICE, ARMS, KINDS = "fixed28", ("a", "c"), ("binary", "type")
STRATA = ("product", "batch", "camera", "bin", "code")


@dataclass
class Baseline:
    pairs: dict
    questions: dict
    lm: object
    frozen: Path
    rules: dict
    controls: dict
    refs: dict
    requests: dict


def views(part, pairs):
    for pid in part:
        for role, side in c.SIDES.items():
            yield pid, side.upper(), pairs[pid][role]["view_id"]


def route(g, rule, vote, binary, kind, hashes, positions):
    """Rebuild the strict stopping and alarm comparisons independently of the worker."""
    early = g < rule["boundary"][CHOICE]
    alarm = False
    if not early:
        fit = rule[c.ARM]
        scores = binary["scores"]
        margin = scores["Yes"] - scores["No"]
        z = sum((v-m)/d for v,m,d in zip((margin,g),fit["mean"],fit["sd"],strict=True))
        alarm = z > fit["t"]
    asked = [] if early else list(KINDS[:1+int(alarm)])
    return dict(depth=16 if early else 32, g=g, alarm=alarm, quadrant=vote if alarm else None,
                binary=None if early else binary, type=kind if alarm else None,
                row_hashes=[] if early else hashes, positions={k:positions[k] for k in asked})


def historical_row(row, q, lm):
    sel = row["selection"]
    cells = sel["query_cells"]
    inp, template, pos, end = qa.layout(lm, q["body"], tuple(cells))
    assert q["prefix"] == lm.prefix and q["question_id"] == row["asked_id"]
    assert sel["ref_anchors"] == qa.POOL and sorted(set(cells)) == cells and len(cells) == 12
    assert 0 <= cells[0] <= cells[-1] < 576 and sel["template_sha256"] == template
    assert sel["pos_sha256"] == pos and row["input"] == inp
    return readings(dict(row, selection=dict(sel, endpoint=end)), q, lm)


def historical(root, hashes):
    """Only W discovery exposures and its pinned X calibration dependencies."""
    data = root/"dataset/data"
    pairs, groups, manifest = cohort(data, hashes)
    assert manifest == worker.MANIFEST and len(pairs) == 1080
    ids = c.load(root/"config/all.json", hashes)
    assert hashes[str(root/"config/all.json")] == worker.IDS and set(ids) == pairs.keys()
    raw = read(data/"questions.jsonl", hashes)
    lock = dict(line.split("  ",1)[::-1] for line in read(data/"MANIFEST.sha256",hashes).decode().splitlines())
    assert sha(raw) == lock["questions.jsonl"]
    questions = {(q["view_id"],q["kind"]):q for q in map(json.loads, raw.splitlines())}
    assert len(questions) == len(raw.splitlines())
    frozen, folds, values, signals, _, decisions = c.controls(
        root, pairs, groups, manifest, hashes, root/"summary/exit")
    rules = {s:calibrate(frozen,pairs,s) for s in c.SUPPORTS}
    controls = t8.expected_controls(root,pairs,manifest,set(ids),hashes)
    old = t8.lookup(root,manifest,set(ids),pairs,hashes)
    native = c.native(root,"core01",manifest,hashes,questions,"short")
    lm = tokenizer("qwen")
    refs, requests = {}, {}
    base = Baseline(pairs, questions, lm, frozen, rules, controls, refs, requests)
    proof = c.load(root/"summary/cascade/audit.json",hashes)
    assert proof["manifest"] == manifest and proof["stage"] == "cascade01"
    for folder, part, s, _, _ in c.jobs(root,"cascade01",manifest,hashes,"e002.inc_cascade"):
        cfg = folder/"provenance/cascade.json"
        assert c.load(cfg,hashes)["rules"] == folds[s]
        path = folder/"answers/cascade.jsonl"
        lines = read(path,hashes).splitlines()
        assert hashes[str(path)] == proof["inputs"][str(path)] and hashes[str(cfg)] == proof["inputs"][str(cfg)]
        for line,(pid,side,v) in zip(lines,views(part,pairs),strict=True):
            r = json.loads(line)
            p, rid = pairs[pid], pairs[pid]["support"][s]
            assert r["key"] == [s,v] and r["fingerprint"] == hashes[str(cfg)] and r["status"] == "passed"
            assert (s,v) not in requests and (r["support"],r["pair_id"],r["view_id"],r["support_view"]) == (s,pid,v,rid)
            ref = r["reference"]
            value = dict(bytes=ref["bytes"], pixels=ref["pixels_sha256"], hashes=ref["hashes"])
            assert refs.setdefault((s,rid),value) == value
            c.validate_decision(r,side.lower(),folds[s][p["product"]],values[s,pid],decisions)
            g = r["geometry"]["g16"]["score"]
            vote = None
            if not r["early"]:
                votes = [r["geometry"][k]["quadrant"] for k in c.ORDER]
                vote = max(votes, key=votes.count)
            assert vote == r["vote"]
            records = {k:native[s,v,k] for k in KINDS}
            answers = {k:old[s,v,c.ARM,k] for k in KINDS}
            cells = records["binary"]["selection"]["query_cells"]
            rows = answers["binary"]["rows"]
            grades = {}
            for k, rec in records.items():
                assert rec["selection"]["query_cells"] == cells and answers[k]["rows"] == rows
                grades[k] = historical_row(rec,questions[v,k],lm)
            pos = {k:z["positions"] for k,z in answers.items()}
            d = route(g,rules[s][p["product"]],vote,answers["binary"]["answer"],
                      answers["type"]["answer"],rows,pos)
            t8.certify(dict(arm=CHOICE,response=d),old,controls,signals,side,s,v,pid)
            assert d["depth"] == (16 if r["early"] else 32) and d["alarm"] == r["alarms"]["original_t10"]
            assert list(d["positions"]) == [a["kind"] for a in r["answers"]]
            for a in r["answers"]:
                rec = records[a["kind"]]
                assert all(a[k] == rec[k] for k in ("answer","scores","question_id","body_sha256","input"))
                assert all(rec["selection"][k] == z for k,z in a["selection"].items())
            requests[s,v] = dict(pid=pid, rid=rid, pixels=r["pixels_sha256"], geometry=r["geometry"],
                                 vote=vote, response=d, grades=grades, cells=cells,
                                 tops={k:rec["answer"]["top"] for k,rec in records.items()})
    assert len(requests) == 4320
    check_hot(root,base,hashes)
    return base


def check_hot(root, base, hashes):
    """Read all three fixed28 repetitions on the two T8 batches from the accepted raw shards."""
    manifest = worker.MANIFEST
    protocol, ids = version(root)
    for name in ("t8-protocol","preregistered","t6-sensitivity","expand_1","expand_6"):
        read(root/f"config/{name}.json",hashes)
    audit = c.load(root/"summary/hot/audit.json",hashes)
    assert audit["manifest"] == manifest and audit["protocol"] == t8.h.PROTOCOL
    wanted = {(s,v) for s in c.SUPPORTS for _,_,v in views(ids,base.pairs)}
    assert set(ids) == {pid for pid,p in base.pairs.items() if p["batch"] in ("expand_1","expand_6")}
    for folder, part, s, _, _ in c.jobs(root,"hot01",manifest,hashes,"e002.inc_hot"):
        path = folder/"answers/hot.jsonl"
        lines = read(path,hashes).splitlines()
        cfg = folder/"provenance/hot.json"
        assert c.load(cfg,hashes)["rules"] == base.rules[s]
        assert hashes[str(path)] == audit["inputs"][str(path)] and hashes[str(cfg)] == audit["inputs"][str(cfg)]
        for line,(pid,_,v) in zip(lines,views(part,base.pairs),strict=True):
            wanted.remove((s,v))
            x, ref = json.loads(line), base.requests[s,v]
            assert x["fingerprint"] == hashes[str(cfg)] and x["key"] == [s,v] and x["status"] == "passed"
            assert (x["pid"],x["view"],x["pixels"],x["rid"]) == (pid,v,ref["pixels"],ref["rid"])
            chosen = [z for z in x["seq"] if z["arm"] == CHOICE]
            assert [z["rep"] for z in chosen] == list(range(protocol["repeats"]))
            assert all(z["response"] == ref["response"] for z in chosen)
            ref["hot"] = True
    assert not wanted


def readings(row, q, lm):
    result = qa.answer(row,q,lm)
    if q["kind"] == "binary":
        for mode in ("strict","period"):
            z = scoring.outcome(q,row["answer"],mode)
            result[mode+"_pred"] = z["parsed"]
            result[mode+"_invalid"] = int(not z["valid"])
    return result


def answer(a, detail, q, cells, lm, rows, bank):
    """Translate the live packet to the standard parser after verifying all decode positions."""
    info, template, pos, end = qa.layout(lm,q["body"],tuple(cells))
    ids, scores = a["ids"], a["scores"]
    choices = candidates(q)
    assert detail["template"] == template and detail["positions"] == pos and detail["end"] == end
    assert detail["anchors"] == [[15+i for i in qa.POOL],info["query_index"]]
    assert detail["candidates"] == choices and a["length"] == info["length"]
    assert detail["decode"] == [[end+i]*3 for i in range(1,len(ids))]
    assert type(a["tie"]) is bool and type(a["library"]) is int
    assert ids and all(type(i) is int and i >= 0 for i in ids+detail["top"][0])
    embeds = detail["embeds"]
    key = (template,pos,*rows)
    assert re.fullmatch("[a-f0-9]{64}",embeds)
    assert bank.setdefault(key,embeds) == embeds and bank.setdefault(embeds,key) == key
    values = sorted(scores.values(),reverse=True)
    margin = scores["Yes"]-scores["No"] if q["kind"]=="binary" else values[0]-values[1]
    record = dict(ids=ids, text=a["text"], stop=a["stop"], first_token=ids[0], steps=len(ids),
                  library_token=a["library"], bf16_tie=a["tie"], top=detail["top"],
                  decode_first=detail["decode"][0][0] if len(ids)>1 else None,
                  first_in_candidates=ids[0] in choices, decode_ok=True)
    row = dict(q, answer=record, scores=scores, selection={"endpoint":end}, margin=margin,
               status="passed", body_sha256=sha(q["body"].encode()), variant="base")
    return readings(row,q,lm)


def sequence(x, support, prev):
    """Check every timing record, then collapse only identical generations and audit packets."""
    v, seq = x["view"], x["seq"]
    assert len(seq) == 6
    first, times = {}, []
    for i,z in enumerate(seq):
        rep, pos = divmod(i,2)
        arm = worker.order(v,support,rep)[pos]
        assert (z["rep"],z["index"],z["arm"]) == (rep,pos,arm)
        start, elapsed = z["start"], z["elapsed"]
        assert type(start) is type(elapsed) is int and start >= prev and elapsed > 0
        prev = start+elapsed
        visual, tail = z["visual_ms"], z["tail_ms"]
        assert math.isfinite(visual) and 0 < visual <= elapsed/1e6
        d = z["response"]
        early = d["depth"] == 16
        if early:
            assert tail is None
        else:
            assert tail is not None and 0 < tail <= visual
        assert z["hooks"] == ([] if early else ["tail","merger"])
        assert z["mlp"] == ([] if early or arm=="a" else list(range(25,32)))
        packet = (d,z["detail"])
        assert first.setdefault(arm,packet) == packet
        times.append(dict(arm=arm, rep=rep, index=pos, start_ns=start, elapsed_ns=elapsed,
                          ms=elapsed/1e6, visual_ms=visual, tail_ms=tail))
    return first, times, prev


def projection(doc, first, needed):
    assert (doc is not None) == needed
    if needed:
        assert doc["rows"] == first["c"][0]["row_hashes"]
        stats = worker.mlp.validate(doc["trace"],"c")
        assert all((z["width"],z["hidden"]) == (1280,3420) for z in doc["trace"])
        assert stats["rows"] == 7*576 and stats["check_rows"] == 7*2304
        return stats


def score_request(base, s, v, arm, packet, diagnostic, bank):
    """Charge only timed calls. Fill the separate diagnostic outcome for continuations."""
    ref = base.requests[s,v]
    d, details = packet
    orig = ref["response"]
    if arm == "a":
        assert d == orig
    rule = base.rules[s][base.pairs[ref["pid"]]["product"]]
    rows = d["row_hashes"]
    assert type(d["alarm"]) is bool and d["depth"] == orig["depth"]
    assert details.keys() == d["positions"].keys()
    positions = {k:details[k]["positions"] for k in details}
    assert d == route(orig["g"],rule,ref["vote"],d["binary"],d["type"],rows,positions)
    early, alarm = d["depth"] == 16, d["alarm"]
    assert early or d["binary"] is not None
    assert (d["type"] is not None) == alarm
    assert (diagnostic is not None) == (arm == "c" and not early and not alarm)
    if not early:
        old = orig["row_hashes"]
        assert len(rows) == 4 and rows[:2] == old[:2] and rows[3] == old[3]
        assert re.fullmatch("[a-f0-9]{64}",rows[2]) and (rows[2] != old[2]) == (arm=="c")
    cost = dict(early=int(early), alarm=int(alarm), binary=int(not early), type=int(alarm),
                blocks=d["depth"], tokens=0, input=0, visual=28*(int(not early)+int(alarm)))
    result = dict(yes=None, diag=None, quadrant=d["quadrant"], **cost)
    parsed = {}
    for kind in (() if early else KINDS):
        q = base.questions[v,kind]
        if kind in details:
            a, detail, origin = d[kind], details[kind], "timed"
            result["tokens"] += len(a["ids"])
            result["input"] += a["length"]
        elif arm == "a":
            assert kind == "type"
            parsed[kind] = dict(ref["grades"][kind], origin="short", timed=0)
            continue
        else:
            assert kind == "type" and diagnostic["rows"] == rows
            a, detail, origin = diagnostic["answer"], diagnostic["detail"], "diagnostic"
        metric = answer(a,detail,q,ref["cells"],base.lm,rows,bank)
        if arm == "a":
            assert metric == ref["grades"][kind] and detail["top"] == ref["tops"][kind]
        parsed[kind] = dict(metric, origin=origin, timed=int(origin=="timed"))
    if not early:
        result.update(yes=int(parsed["binary"]["first_token"]==scoring.YES), diag=parsed["type"]["correct"])
    return result, parsed


def pair(base, pid, s, arm, scored):
    p = base.pairs[pid]
    v,n = scored["V"],scored["N"]
    loc = base.questions.get((p["visible"]["view_id"],"location"))
    located = int(v["alarm"] and v["quadrant"] == loc["truth_semantic"]) if loc else None
    correct = int(v["alarm"] and v["diag"])
    row = dict(pair_id=pid,support=s,arm=arm,**{k:p[k] for k in STRATA},
               hit=v["alarm"],fp=n["alarm"],located=located,type_correct=correct,
               joint=located*correct if loc else None,n_type_wrong=int(n["alarm"] and not n["diag"]),
               V_no_type=0)
    for role,r in scored.items():
        for key in ("binary","type","blocks","visual","yes","diag"):
            row[role+"_"+key] = r[key]
    if arm == "a":
        old = base.controls[s,pid,CHOICE]
        for k,value in old.items():
            if k != "arm":
                assert ("" if row[k] is None else str(row[k])) == value, (s,pid,k)
    return row


def warmups(order, support, replies):
    expected = []
    for j in range(9):
        v = order[j%len(order)]
        for arm in worker.order(v,support,j):
            d = replies[v,arm]
            expected.append(dict(view=v,arm=arm,forced=j==0,depth=32 if j==0 else d["depth"],
                                 binary=j==0 or bool(d["binary"]),type=j==0 or bool(d["type"])))
    return expected


def clock(plan, worker_log, events, begin, end):
    """Relate monotonic request times to the worker ledger, then the dispatch wall timestamps."""
    left, real, right = plan["clock"]
    assert 0 < left <= right and all(type(x) is int for x in (left,real,right))
    epoch = real/1e9
    assert worker_log["start"] <= begin["epoch"] <= epoch <= end["epoch"] <= worker_log["end"]
    assert abs(end["seconds"]-(end["epoch"]-begin["epoch"])) < .003
    for key,event in zip(("start","end"),(begin,end)):
        assert abs(datetime.fromisoformat(event["t"]).timestamp()-event["epoch"]) < 2
        assert abs(datetime.fromisoformat(events[key]["time"]).timestamp()-worker_log[key]) < 2
    return real-(left+right)//2


def shard(root, folder, s, part, cmd, files, base, assignment, events, hashes):
    assert cmd[:5] == ["e002.inc_offer","--source",str(root/"dataset"),"--pairs",str(folder/"pairs.json")]
    assert len(cmd)==9 and dict(zip(cmd[5::2],cmd[6::2])) == {"--frozen":str(base.frozen),"--support":s}
    proof = folder/"provenance/offer.json"
    plan = c.load(proof,hashes)
    log = c.load(folder/"logs/latest.json",hashes)
    assert assignment == (log["attempt"],log["gpu"],log["uuid"]) and plan["gpu"] == log["uuid"]
    assert c.load(folder/f'logs/{log["attempt"]}.json',hashes) == log
    assert log["code"] == 0 and log["seen"] and not log["reason"] and log["samples"] and log["peak_mib"] > 10000
    assert Path(log["log"]).resolve() == folder/f'logs/{log["attempt"]}.log'
    read(Path(log["log"]),hashes)
    assert plan["support"] == s and plan["pid"] == log["pid"] and plan["rules"] == base.rules[s]
    assert plan["source"] == str(root/"dataset") and plan["frozen"] == str(base.frozen)
    assert plan["pairs"] == hashes[str(folder/"pairs.json")] and plan["manifest"] == worker.MANIFEST
    assert plan["module"] == files["e002/inc_offer.py"] == digest(worker.__file__)
    assert plan["model"] == load_pilot()["revisions"]["qwen"] and plan["torch"] == "2.4.1+cu121"
    assert "3090" in plan["gpu_name"] and plan["batch"] == 1 and plan["backend"] == "sdpa"
    assert plan["dtype"] == "bfloat16" and plan["warm"] == 8 and plan["repeats"] == 3
    refs = plan["references"]
    assert refs.keys() == {base.pairs[i]["support"][s] for i in part}
    for rid,x in refs.items():
        assert x["ns"] > 0 and x == dict(base.refs[s,rid],ns=x["ns"])
    begin,end = map(json.loads,read(folder/"logs/timing.jsonl",hashes).splitlines())
    for z,label in ((begin,"start"),(end,"end")):
        assert z["event"] == label and z["name"] == "inc-offer" and z["host"] == "gpu41"
        assert z["pid"] == log["pid"] and z["support"] == s
    assert begin["gpus"] == [log["uuid"]] and begin["counts"] == {"pairs":len(part)}
    assert end["status"] == "passed" and 10000 < end["peak_alloc_mib"] <= end["peak_reserved_mib"]
    raw = read(folder/"answers/offer.jsonl",hashes)
    assert end["notes"] == dict(sha=sha(raw),manifest=worker.MANIFEST)
    offset = clock(plan,log,events,begin,end)
    hw = dict(worker=folder.name,support=s,gpu=log["gpu"],uuid=log["uuid"],device=plan["gpu_name"],
              pid=log["pid"],attempt=log["attempt"],start=log["start"],end=log["end"],seconds=end["seconds"],
              sampled_mib=log["peak_mib"],peak_mib=end["peak_alloc_mib"],peak_reserved_mib=end["peak_reserved_mib"],
              samples=log["samples"],references=len(refs),ref_bytes=sum(x["bytes"] for x in refs.values()),
              ref_ms=sum(x["ns"] for x in refs.values())/1e6,clock_offset_ns=offset,
              clock_span_ns=plan["clock"][2]-plan["clock"][0],fingerprint=hashes[str(proof)])
    return plan, hw, raw.splitlines(), end


def medians(times, arm):
    part = [z for z in times if z["arm"]==arm]
    assert len(part)==3
    return {k:None if part[0][k] is None else float(np.median([z[k] for z in part]))
            for k in ("ms","tail_ms","visual_ms")}


def collect(folder, s, part, base, plan, hw, lines, end, tables, seen, bank):
    order, replies, requests = [], {}, defaultdict(dict)
    prev = plan["clock"][2]
    audited, diagnostics = False, 0
    for i,(line,(pid,side,v)) in enumerate(zip(lines,views(part,base.pairs),strict=True),1):
        x, ref = json.loads(line), base.requests[s,v]
        assert x["fingerprint"] == hw["fingerprint"] and x["status"] == "passed"
        assert x["key"] == [s,v] and x["pid"] == pid == ref["pid"] and x["view"] == v
        assert all(x[k] == ref[k] for k in ("geometry","pixels","rid")) and (s,v) not in seen
        seen.add((s,v))
        order.append(v)
        packets, times, prev = sequence(x,s,prev)
        ctx = dict(worker=folder.name, gpu=hw["gpu"], support=s, pair_id=pid, role=side, view_id=v,
                   **{k:base.pairs[pid][k] for k in STRATA})
        if i == 1:
            hw["first_ns"] = times[0]["start_ns"]
        for z in times:
            tables["repeats"].append(dict(**ctx,**z,epoch_ns=z["start_ns"]+hw["clock_offset_ns"]))
        proof = projection(x["audit"],packets,not audited and ref["response"]["depth"] == 32)
        if proof is not None:
            tables["projections"].append(dict(**ctx,**proof))
            audited = True
        diagnostics += int(x["diagnostic"] is not None)
        for arm in ARMS:
            replies[v,arm] = packets[arm][0]
            outcome, grades = score_request(base,s,v,arm,packets[arm],x["diagnostic"] if arm=="c" else None,bank)
            requests[pid,arm][side] = outcome
            tables["times"].append(dict(**ctx,arm=arm,**outcome,**medians(times,arm),
                                        hot_checked=int(arm=='a' and ref.get("hot",False)),line=i,row_sha=sha(line)))
            for kind,grade in grades.items():
                tables["answers"].append(dict(**ctx,arm=arm,kind=kind,**grade,line=i,
                                             question_id=base.questions[v,kind]["question_id"]))
    assert audited and plan["warmups"] == warmups(order,s,replies)
    assert (prev+hw["clock_offset_ns"])/1e9 <= end["epoch"]+2
    counts = dict(pairs=len(part),queries=len(lines),executions=6*len(lines),audits=1,
                  warm=len(plan["warmups"]),supports=hw["references"])
    if diagnostics:
        counts.update(diagnostics=diagnostics)
    assert end["counts"] == counts
    hw.update(last_ns=prev,**counts)
    hw.setdefault("diagnostics",0)
    tables["hardware"].append(hw)
    for (pid,arm),scored in requests.items():
        tables["cases"].append(pair(base,pid,s,arm,scored))


def check_devices(hardware, cards):
    devices, schedules = {}, defaultdict(list)
    for r in hardware:
        card, uid = r["gpu"],r["uuid"]
        assert card in cards and re.fullmatch("GPU-[a-f0-9-]{36}",uid)
        assert devices.setdefault(card,uid) == uid
        schedules[uid].append(r)
    assert len(schedules) == len(devices)
    for jobs in schedules.values():
        ordered = sorted(jobs,key=lambda r:r["start"])
        for a,b in zip(ordered,ordered[1:]):
            assert a["end"] <= b["start"] and a["last_ns"] <= b["first_ns"]


def sensitivity(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["support"],row["arm"],row["role"],row["kind"],row["origin"]].append(row)
    for (s,a,role,k,origin),group in sorted(groups.items()):
        cols = ["correct","invalid","tie","changed_tie","library_first_correct","steps"]
        if k=="binary":
            cols += ["strict_correct","strict_invalid","period_correct","period_invalid"]
        yield dict(support=s,arm=a,role=role,kind=k,origin=origin,n=len(group),
                   **{key:sum(z[key] for z in group) for key in cols})


def validate(root,stage,hashes):
    starts = t8.assignments(root,stage,hashes)
    events = defaultdict(dict)
    for event in map(json.loads,read(root/f"logs/{stage}-dispatch.log",hashes).splitlines()):
        if event["event"] in ("start","end"):
            events[event["name"]][event["event"]] = event
    queue = c.load(root/f"config/{stage}.queue.json",hashes)
    snap = verify_source(root,stage,queue)
    hashes[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    assert starts and len(starts) == len(queue["jobs"])
    assert {j["name"] for j in queue["jobs"]} == starts.keys()
    base = historical(root,hashes)
    tables, seen, bank = defaultdict(list), set(), {}
    for folder,part,s,files,cmd in c.jobs(root,stage,worker.MANIFEST,hashes,"e002.inc_offer"):
        name = folder.name
        plan,hw,lines,end = shard(root,folder,s,part,cmd,files,base,starts.pop(name),events[name],hashes)
        collect(folder,s,part,base,plan,hw,lines,end,tables,seen,bank)
    assert not starts and seen == base.requests.keys()
    check_devices(tables["hardware"],queue["cards"])
    assert len(tables["times"]) == 8640 and len(tables["cases"]) == 4320 and len(tables["repeats"]) == 25920
    assert sum(z["hot_checked"] for z in tables["times"]) == 1440
    assert sum(z["timed"] for z in tables["answers"]) == sum(z["binary"]+z["type"] for z in tables["times"])
    tables["sensitivity"] = list(sensitivity(tables["answers"]))
    return tables


def run(root,stage,out):
    root, out = root.resolve(strict=True),out.resolve()
    require(__debug__ and stage=="offer01" and out==root/"summary/offer" and not out.exists(),"fresh M10")
    hashes = {}
    tables = validate(root,stage,hashes)
    out.mkdir(parents=True)
    files = {}
    for name,rows in tables.items():
        path = out/(name+".csv")
        table(path,rows)
        files[path.name] = digest(path)
    helpers = ("inc_hot","inc_hot_check","inc_cascade_check","inc_shared_check","inc_order_check",
               "inc_account","inc_offer","inc_compact_vision","inc_source_swap_check","inc_score",
               "inc_counterpart_check","inc_fuse","inc_geom_fuse","lm","scoring","main_table","runlog","config")
    counts = {name:len(rows) for name,rows in tables.items()}
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),module=digest(__file__),stage=stage,
        manifest=worker.MANIFEST,n=1080,helpers={k:digest(Path(__file__).with_name(k+".py")) for k in helpers},
        inputs=hashes,sha=files,counts=counts,hot_requests=1440,
        timing="B1 paired medians of three. ms is synchronized wall, visual_ms is a device interval, "
               "tail_ms covers block 25 through merger. No tail on early exit. epoch_ns estimates wall "
               "time from the post-warmup perf_counter_ns bracket. Ledger alignment tolerance 2 seconds.",
        evidence="Every timed c continuation logs 7 layer entries. One extra continuation per shard "
                 "audits all three actual projection widths per layer. No projection replay in latency. "
                 "Template, positions and anchors reconstructed on CPU. Embedding hashes checked for "
                 "consistent input mapping, without re-running the model.",
        scoring="Binary yes uses first token. Type diag is one-letter correctness among continuations. "
                "Only timed answers count toward service costs and actual alarm outcomes. short uses "
                "W core12.pool type when a did not ask. diagnostic uses an extra type generation for c. "
                "library_first_correct scores only the BF16 opening token. No answer on early exit."))
    print(out,counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--stage",required=True)
    run(**vars(parser.parse_args()))

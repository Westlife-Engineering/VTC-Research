"""H2 CPU audit. Verify immutable X inputs, every answer and one probability
vector per layer. Other heads/rows retain aggregate device-side checks only.
"""
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import inc_type_focus as f
from .config import digest, hkey
from .inc_counterpart_check import answer, layout, semantic, tokenizer
from .inc_focus import require
from .inc_parent import emit
from .inc_type_focus import ARMS, LAYERS
from .questions import NONE, reordered
from .runlog import tensor_digest, write_json

METRICS = ("mass","conditional_l1","moved","selected_gain","mass_error","multiset_error",
           "leak","gap","changed_heads_rows","changed_rows","changed_pred_heads")


def verify_trace(trace, indices, arm, length):
    require([z["layer"] for z in trace]==list(LAYERS),"bad layer sequence")
    n = length-105
    for z in trace:
        layer = z["layer"]
        s,t = [np.asarray(z[k],dtype=np.float64) for k in ("stock","target")]
        require(z["rows"]==n and n>0 and z["witness"]==[(layer*5)%28,(layer*11)%n]
                and s.shape==t.shape==(24,) and min(s.min(),t.min())>=0 and s.sum()<=1+1e-6
                and all(math.isfinite(z[k]) for k in METRICS),"invalid witness")
        w = s.copy()
        if 0<len(indices)<24:
            w[indices] *= 4
            w *= s.sum()/max(1e-30,w.sum())
            if arm=="shuffle":
                order = np.argsort(s,kind="stable").reshape(6,4)
                w[order] = w[np.roll(order,1,axis=1)]
        require(np.allclose(t,w,atol=1e-8,rtol=1e-6) and abs(s.sum()-t.sum())<1e-6
                and 0<=z["mass_error"]<1e-6 and z["multiset_error"]==z["leak"]==0
                and 0<=z["mass"]<=1.000001 and 0<=z["conditional_l1"]<=2.000001
                and abs(z["selected_gain"])<=z["moved"]+1e-6<=z["mass"]+2e-6
                and (0<=z["changed_rows"]<=n) and z["changed_rows"]<=z["changed_heads_rows"]<=28*z["changed_rows"]
                and 0<=z["changed_pred_heads"]<=min(28,z["changed_heads_rows"])
                and (z["gap"]>0)==(z["changed_rows"]>0), "attention audit")
        if len(indices) in (0,24):
            require(z["moved"]==z["conditional_l1"]==z["changed_rows"]==0, "nonidentity null")
        elif arm!="shuffle":
            require(abs(z["selected_gain"]-z["moved"])<1e-6, "movement outside selected subset")


def inputs(sample,args,lm,q,pair,old,votes):
    sup = args.support
    item = sample.items[q["view_id"]]
    path = f.feature(args.cache.resolve(),sup,item)
    sha = digest(path)
    require(sha==old["selection"]["source_hash"], "feature hash")
    data = torch.load(path,weights_only=True,map_location="cpu")
    rid = pair["support"][sup]
    require(data["view_id"]==q["view_id"]==pair[q["role"]]["view_id"]
            and data["support_view_id"]==rid and data["support"]==sup and data["manifest"]==f.MANIFEST
            and tuple(data["taps"])==f.native.TAPS and data["image"]==item["image_sha256"], "feature identity")
    sel,inp = layout(lm,"qwen",q,data)
    cells = sel["query_cells"]
    sel.update(source=str(path),source_hash=sha,support=sup,support_view_id=rid)
    parent = old["selection"]
    hashes = parent["row_hashes"]
    require(hashes[1:]==[tensor_digest(z) for z in (torch.tensor(sel["ref_anchors"]),
                data["z"][cells],torch.tensor(cells))] and parent["reference"]=={"source":"pool","grid":[8,8]}
            and parent["query_mode"]=="late24" and parent["ref_mode"]=="avg64" and parent["expression"] is None,
            "parent route")
    for k in ("query_cells","ref_anchors","support","support_view_id","source","source_hash"):
        require(parent[k]==sel[k], "parent selection "+k)
    if f.variant(args)==old["variant"]:
        require(old["input"]==inp and all(sel[k]==parent[k] for k in ("pos_sha256","template_sha256")),
                "parent template changed")
    sel["row_hashes"] = hashes
    d = data["dev"][f.native.TAPS.index(24)].float().tolist()
    ranked = sorted(cells,key=lambda i:(-d[i],i))
    win = max(votes,key=votes.count)
    zones = [2*(i>=288)+int(i%24>=12) for i in cells]
    target = [j for j,k in enumerate(zones) if k==f.QUADS.index(win)]
    blind = sorted(range(24),key=lambda j:hkey(42,"H2",[item["resized_sha256"],str(cells[j])]))
    ids = dict(base=[], vote=target, shuffle=target,
               opposite=[j for j,k in enumerate(zones) if k==3-f.QUADS.index(win)],
               top=sorted(cells.index(i) for i in ranked[:len(target)]), blind=sorted(blind[:len(target)]))
    return inp, sel, dict(indices=ids,votes=votes,quadrant=win,ranked=ranked)


def shard_info(sample,args,shard):
    root,wave = sample.run.parent,shard.parent.name
    require(shard.parent.parent==root/"work","foreign shard")
    queue = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    cfg = json.loads(queue.read_bytes())
    job, = [j for j in cfg["jobs"] if j["run"]==str(shard)]
    latest = json.loads((shard/"logs/latest.json").read_bytes())
    end = json.loads((shard/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = shard/"answers/type_focus.jsonl"
    pairfile = shard/"pairs.json"
    meta = shard/"provenance/type_focus.json"
    ids,m,fp = json.loads(pairfile.read_bytes()),json.loads(meta.read_bytes()),digest(meta)
    files = json.loads(snap.read_bytes())["files"]
    cmd = job["cmd"]
    require(cfg["run"]==str(root) and cfg["stage"]==wave and cfg["source_hash"]==digest(snap)
            and latest["passed"] and latest["code"]==0 and latest["name"]==job["name"]==shard.name
            and latest["stage"]==wave and latest["argv"][-len(cmd):]==cmd
            and cmd[:5]==["e002.inc_type_focus","--source",str(sample.run),"--pairs",str(pairfile)]
            and cmd[cmd.index("--cache")+1]==str(args.cache.resolve())
            and cmd[cmd.index("--support")+1]==args.support and ("--shift" in cmd)==args.shift
            and m==f.metadata(sample,args,pairfile) and all(files[k]==v for k,v in m["files"].items())
            and m["manifest"]==job["data_sha256"] and m["pairs_sha"]==job["pairs_sha256"]
            and len(set(ids))==len(ids)==job["n"]>0 and end["event"]=="end" and end["status"]=="passed"
            and end["fingerprint"]==fp and end["notes"]["answers_sha"]==digest(path)
            and end["notes"]["expected"]==len(ids)*2*len(ARMS),"inconsistent shard")
    return ids,path,dict(source=digest(snap),queue=digest(queue),meta=fp,pairs_sha=digest(pairfile),
                         rows=end["notes"]["expected"],sha256=end["notes"]["answers_sha"])


def outcome(row,lm,q,code):
    # q already carries the shifted menu when requested. Bypass double shift in join().
    z = answer(dict(row,variant="base"),lm,q)
    case = semantic(z,code)
    raw = {z["menu"][k]:v for k,v in z["scores"].items()}
    first,lib = [z["menu"].get(chr(z[k]+33),"invalid") for k in ("first","library")]
    case.update(first=first, first_id=z["first"], library_id=z["library"], text=row["answer"]["text"],
                truth=q["truth_semantic"],truth_letter=q["truth_letter"],specific=int(case["actual"] not in (NONE,"invalid")),
                first_correct=int(first==q["truth_semantic"]),library_correct=int(lib==q["truth_semantic"]),
                target_minus_none=raw[code]-raw[NONE],steps=z["steps"],
                **{"logp_"+k:v for k,v in raw.items()})
    return case


def check_group(sample,args,lm,pair,q,group,parent,votes,first,traces):
    old,locator = parent
    tag,qid = f.variant(args),q["question_id"]
    require(set(group)==set(ARMS),"missing arm")
    asked = reordered(q) if args.shift else q
    inp,sel,choice = inputs(sample,args,lm,asked,pair,old,votes)
    code, = [z["truth_semantic"] for z in sample.by_pair[pair["pair_id"]]
             if z["kind"]=="type" and z["role"]=="visible"]
    result,initial = [],set()
    for arm in ARMS:
        row,filename,line = group[arm]
        replay = arm=="base" and first and old["variant"]==tag
        reuse = arm=="base" and not first and old["variant"]==tag
        require(row["key"]==[arm,tag,qid] and row["variant"]==tag and row["arm"]==arm
                and row["test"]=="inc-type-focus" and row["support"]==args.support
                and row["question_id"]==qid and row["asked_id"]==asked["question_id"]
                and row["parent"]==locator and row["choice"]==choice and row["input"]==inp
                and all(row["selection"][k]==v for k,v in sel.items())
                and all(row[k]==q[k] for k in ("small_batch","defect_code"))
                and row["seconds"]>=0 and row["replay"]==replay, "input mismatch")
        if arm=="base" and old["variant"]==tag:
            require(f.native.same(row,old) and row["answer"]==old["answer"], "base replay")
        ids = choice["indices"][arm]
        target = choice["indices"]["vote"]
        case = dict(arm=arm,variant=tag,support=args.support,pair_id=q["pair_id"],view_id=q["view_id"],
                    question_id=qid, role=q["role"], product=q["product"],camera=q["camera"],area=q["area_bin"],
                    code=code, batch=pair["batch"],quadrant=choice["quadrant"], k=len(ids),k_vote=len(target),
                    empty=int(not ids),full=int(len(ids)==24),overlap=len(set(ids)&set(target)),
                    seconds=row["seconds"],extra_macs=row["extra_macs"],replay=int(replay),reused=int(reuse),
                    path=filename,line=line,parent_path=locator["path"],parent_line=locator["line"])
        case.update(outcome(row,lm,asked,code))
        if reuse:
            require(row.get("reused_from")==f.BASE and row["seconds"]==row["extra_macs"]==0
                    and not row["trace"], "reuse")
        else:
            require("reused_from" not in row and row["extra_macs"]==f.extra_macs(inp["length"]), "cost")
            verify_trace(row["trace"],ids,arm,inp["length"])
            initial.add(row["trace"][0]["initial"])
            for t in row["trace"]:
                traces.append(dict(arm=arm,support=args.support,variant=tag,question_id=qid,role=q["role"],
                                   pair_id=q["pair_id"],k=len(ids),layer=t["layer"],rows=t["rows"],
                                   **{k:t[k] for k in METRICS}))
            if len(ids) in (0,24):
                base = group["base"][0]
                require(f.native.same(row,base) and row["answer"]==base["answer"], "inert arm answer")
        result.append(case)
    require(len(initial)==1 and len(initial.pop())==64,"first stock distribution mismatch")
    return result


def tables(cases,traces):
    groups,contrasts = defaultdict(list),defaultdict(list)
    for r in cases:
        groups[r["arm"],r["role"],""].append(r)
        groups[r["arm"],r["role"],r["product"]].append(r)
        contrasts[r["question_id"]].append(r)
    main,product,flips = [],[],[]
    for (arm,role,prod), rows in groups.items():
        sums = ("correct","specific","invalid","rank1","forced_tie","bf16_tie","library_changed","library_correct",
                "first_correct","extra_macs","seconds","reused","replay","empty","full")
        means = ("k","overlap","E","target_minus_none","top_margin","gate")
        rec = dict(arm=arm,role=role,support=rows[0]["support"],variant=rows[0]["variant"],n=len(rows),
                   **{k:sum(r[k] for r in rows) for k in sums},
                   **{"mean_"+k:sum(r[k] for r in rows)/len(rows) for k in means})
        if prod:
            product.append(dict(rec,product=prod))
        else:
            main.append(rec)
    for qid,rows in contrasts.items():
        index = {r["arm"]:r for r in rows}
        for a in rows:
            for ref in ARMS:
                if ref==a["arm"] or (a["arm"]!="vote" and ref!="base"):
                    continue
                b = index[ref]
                flips.append(dict(arm=a["arm"],reference=ref,support=a["support"],variant=a["variant"],
                                  question_id=qid,role=a["role"],pair_id=a["pair_id"],product=a["product"],
                                  code=a["code"],before=b["actual"],after=a["actual"],
                                  saved=int(a["correct"]>b["correct"]),lost=int(a["correct"]<b["correct"]),
                                  rank_saved=int(a["rank1"]>b["rank1"]),rank_lost=int(a["rank1"]<b["rank1"]),
                                  delta_E=a["E"]-b["E"],delta_gate=a["gate"]-b["gate"]))
    return dict(cases=cases,trace=traces,main=main,product=product,flips=flips)


def run(args):
    sample = f.Sample(args.source.resolve(strict=True))
    out = args.output.resolve()
    require(not out.exists() and out.is_relative_to(sample.run.parent/"summary"), "new X summary required")
    pairs = {p["pair_id"]:p for p in sample.pairs}
    questions = {q["question_id"]:q for q in sample.questions if q["kind"]=="type"}
    require(len(pairs)==360 and len(questions)==720,"type coverage")
    old = f.originals(sample,args,questions)
    votes = f.proposals(sample,args.support)
    lm = tokenizer("qwen")
    seen,shards,cases,traces = set(),{},[],[]
    for directory in args.runs:
        ids,path,proof = shard_info(sample,args,directory.resolve(strict=True))
        require(set(ids)<=pairs.keys() and not seen.intersection(ids),"foreign or overlapping shard")
        seen.update(ids)
        shards[str(path)] = proof
        groups = defaultdict(dict)
        with path.open() as stream:
            for line,raw in enumerate(stream,1):
                row = json.loads(raw)
                qid = row["question_id"]
                arm = row["arm"]
                require(qid in questions and questions[qid]["pair_id"] in ids and arm in ARMS and arm not in groups[qid]
                        and row["status"]=="passed" and row["fingerprint"]==proof["meta"], "duplicate or foreign answer")
                groups[qid][arm] = row,str(path),line
        require(len(groups)==len(ids)*2, "incomplete questions")
        for qid,group in groups.items():
            q = questions[qid]
            p = pairs[q["pair_id"]]
            cases.extend(check_group(sample,args,lm,p,q,group,old[qid],votes[q["view_id"]],ids[0]==q["pair_id"],traces))
    require(seen==pairs.keys() and len(cases)==720*len(ARMS),"missing cases")
    require(all(any(z["arm"]==arm and z["changed_rows"]>0 for z in traces) for arm in ARMS[1:]),
            "inert intervention")
    data = tables(cases,traces)
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in data.items():
        emit(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(source=str(sample.run),manifest=sample.manifest_sha256,shards=shards,
               support=args.support,variant=f.variant(args),locks=f.LOCKS,n=len(cases),checker=digest(__file__),
               dependencies={k:digest(f.EXP/"e002"/(k+".py")) for k in
                             ("inc_counterpart_check","inc_order_check","inc_parent","inc_score","scoring")},
               tables={name+".csv":digest(out/(name+".csv")) for name in data},
               scope="Per-layer full reductions on device, one probability witness per layer audited on CPU.",
               cost="Extra FP32 QK and delta-V MACs only. Geometry reused. No latency claim.",
               normal="code and rank1 on normal rows refer to the paired visible class for diagnostics only."))


if __name__=="__main__":
    run(f.arguments(check=True))

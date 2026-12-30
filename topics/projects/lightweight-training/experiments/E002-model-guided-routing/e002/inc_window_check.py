"""CPU acceptance for J3. Reconstruct geometry/positions, compare first answer
to the accepted stock arm, require exact score and input identities. Native AD
values and recomputed supports are GPU-attested, not regenerated on CPU.
"""
from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import inc_window as w, inc_ablate_check as ad, inc_attend_check as native, inc_score as score
from .cohort import Sample
from .config import EXP, digest
from .inc_native import same
from .inc_order_check import validate_answer
from .inc_parent import emit, PARENT
from .inc_relay import selected
from .inc_window import require
from .runlog import tensor_digest, write_json

AUDITS = {"a2full":"0c5b881bb85ff1b489f4169245b9618b0dadcdbafef5b93343545db88f43eed9",
          "x1":"7ade7f4147b03966901de63c6ae8f2ca598b74b3767ed350f416190d08e394c4",
          "ablate":"4f7766d38d71c8dc92852ab871bf1e6cdb414fd16fa71222979363efb07bafc7"}


def read(path):
    return json.loads(path.read_bytes())


def history(sample, questions, model):
    """All raw baseline generations are selected by full key, never by file order."""
    parent = sample.manifest_sha256 == w.P
    sources, files = {}, {}
    if parent:
        record = EXP/f"results/runs/{PARENT}.json"
        path = sample.run/"answers/main.jsonl"
        item, = [r for r in read(record)["evidence"] if r["uri"]=="ssh://gpu41"+str(path)]
        sources[path] = item["sha256"]
        files[str(record)] = digest(record)
    if model=="qwen" or not parent:
        name = "a2full" if parent else "x1" if model=="qwen" else "ablate"
        audit = w.owner(sample)/f"summary/{name}/audit.json"
        doc = read(audit)
        require(digest(audit)==AUDITS[name] and doc["manifest"]==sample.manifest_sha256
                and doc["source"]==str(sample.run), "baseline audit")
        files[str(audit)] = AUDITS[name]
        for p,info in doc["shards"].items():
            sources[Path(p)] = info["sha256"]
    wanted = (["late24.avg64","q16.pool"] if model=="qwen" else
              ["ad-paired"] + ([] if parent else [w.H24]))
    old = {a:{} for a in wanted}
    for p,h in sources.items():
        require(digest(p)==h, "baseline shard changed")
        files[str(p)] = h
        with p.open() as fp:
            for line in fp:
                r = json.loads(line)
                a = score.NAMES.get(r["arm"],r["arm"])
                qid = r["question_id"]
                if a not in old or r["variant"]!="base" or qid not in questions:
                    continue
                require(qid not in old[a] and r["support"]=="R1" and r["key"]==[r["arm"],"base",qid],
                        "duplicate baseline or key mismatch")
                score.join(r, questions[qid])
                old[a][qid] = r
    require(all(rows.keys()==questions.keys() for rows in old.values()), "incomplete old endpoints")
    return old,files


def shard_info(shard,sample,model):
    root,wave = w.owner(sample),shard.parent.name
    snap = root/f"provenance/{wave}/source.json"
    queue = root/f"config/{wave}.queue.json"
    cfg = read(queue)
    require(shard.parent.parent==root/"work" and cfg["stage"]==wave and cfg["run"]==str(root)
            and cfg["source_hash"]==digest(snap), "queue")
    job, = [j for j in cfg["jobs"] if j["run"]==str(shard)]
    latest = read(shard/"logs/latest.json")
    end = json.loads((shard/"logs/timing.jsonl").read_text().splitlines()[-1])
    path,proof,pairs = shard/"answers/window.jsonl",shard/"acceptance/identity.json",shard/"pairs.json"
    cmd = ["e002.inc_window","--source",str(sample.run),"--pairs",str(pairs),"--model",model]
    meta = shard/"provenance/window.json"
    fp,m = digest(meta),read(meta)
    ids,files = read(pairs),read(snap)["files"]
    require(latest["passed"] and latest["code"]==0 and latest["stage"]==wave
            and latest["name"]==job["name"]==shard.name and latest["argv"][-len(cmd):]==cmd==job["cmd"]
            and m==w.metadata(sample,pairs,model) and all(files[k]==v for k,v in m["source_files"].items())
            and m["manifest"]==job["data_sha256"] and m["pairs_sha"]==job["pairs_sha256"]
            and len(set(ids))==len(ids)==job["n"] and end["event"]=="end" and end["status"]=="passed"
            and end["fingerprint"]==fp and end["notes"]["answers_sha"]==digest(path)
            and end["notes"]["identity"]==digest(proof), "shard provenance")
    return ids,path,read(proof),dict(source=digest(snap),queue=digest(queue),meta=fp,pairs_sha=digest(pairs),
               rows=end["notes"]["expected"],sha256=end["notes"]["answers_sha"],proof=digest(proof))


def independent(dev):
    """Independent vectorized selector. Index ties use increasing row-major ID."""
    def rank(layer):
        s = dev[w.TAPS.index(layer)].float().numpy()
        require(s.shape==(576,) and np.isfinite(s).all(), "invalid scores")
        return np.argsort(-s,kind="stable").tolist()
    order = rank(24)
    ids = np.arange(576)
    xy = np.column_stack(np.divmod(ids,24))
    dist = ((xy-xy[order[0]])**2).sum(1)
    ring = [int(x) for x in np.argsort(dist,kind="stable") if x not in order[:8]]
    cells = dict(S=sorted(order[:24]),W=sorted(order[:8]+ring[:16]),G=sorted(rank(16)[:72]))
    free = ~np.isin(ids,cells["S"]+cells["W"])
    anchors = []
    for block in ids.reshape(8,3,24).transpose(0,2,1).reshape(8,72):
        for g in np.array_split(block[free[block]],5):
            d = ((xy[g]*len(g)-xy[g].sum(0))**2).sum(1)
            anchors.append(int(min(g[d==d.min()])))
    return cells,anchors


@lru_cache(maxsize=2048)
def template(lm,model,body):
    if model=="ad":
        return ad.template(lm,body)
    ids = lm.ids_for(lm.template(body),[576,576])
    spans = lm.text_spans(ids,body)
    require(lm.layout(ids)==[(15,591),(593,1169)], "Qwen layout")
    return tensor_digest(ids),ids.numel()-1152,len(spans.stem),len(spans.options)


def positions(model,ri,qi,text):
    if model=="ad":
        return ad.positions(ri,qi,text)
    def vision(start,cells):
        idx = torch.tensor(cells)
        return start + torch.stack((torch.zeros_like(idx),idx//24,idx%24))
    return torch.cat((torch.arange(15).repeat(3,1),vision(15,ri),torch.arange(39,41).repeat(3,1),
                      vision(41,qi),torch.arange(65,65+text-17).repeat(3,1)),1)[:,None]


def verify_row(row,q,model,lm,data):
    a,sel = row["arm"],row["selection"]
    cells,anchors,info,query = data
    require(row["test"]=="inc-window" and row["variant"]=="base" and row["support"]=="R1"
            and row["question_id"]==q["question_id"]==row["asked_id"] and row["seconds"]>=0
            and all(row[k]==q[k] for k in ("small_batch","defect_code")), "answer identity")
    validate_answer(row,q)
    result = score.join(row,q)
    if a in w.ARMS:
        qi,raw = cells[a[1]],cells[a[0]]
        ri = sorted(anchors+raw)
        require(sel["bg_anchors"]==anchors and sel["raw_cells"]==raw
                and sel["overlap"]==len(set(cells["S"]) & set(cells["W"]))
                and (0 < sel["changed"] <= 24 if a.endswith("-roll") else sel["changed"]==0), "intervention geometry")
    else:
        stride = {w.H24:3,w.GLOBAL:6}[a]
        ri = [i for i in range(576) if i//24%stride==i%24%stride==0]
        qi = cells["S" if a==w.H24 else "G"]
    ids,text,stem,opts = template(lm,model,q["body"])
    pos = positions(model,ri,qi,text)
    off = 693 if model=="ad" else 593
    expected = dict(rows_ref=len(ri),rows_query=len(qi),length=text+88,text_tokens=text,
                    stem_tokens=stem,option_tokens=opts,query_index=[off+i for i in qi])
    rh = sel["row_hashes"]
    require(all(sel[k]==v for k,v in info.items()) and sel["ref_anchors"]==ri and sel["query_cells"]==qi
            and sel["comparison"]=="off" and sel["template_sha256"]==ids and sel["endpoint"]==int(pos.max())
            and sel["pos_sha256"]==tensor_digest(pos) and row["input"]==expected and len(rh)==4
            and rh[1]==tensor_digest(torch.tensor(ri)) and rh[3]==tensor_digest(torch.tensor(qi))
            and (model=="ad" or rh[2]==query[a]), "position, content or provenance")
    ans = row["answer"]
    require(ans["text"]==lm.tok.decode(ans["ids"],skip_special_tokens=True)
            and ans["decode_first"]==(sel["endpoint"]+1 if ans["steps"]>1 else None), "decode")
    result["budget"] = len(ri),len(qi)
    return result


def verify_group(rows):
    sels = {a:r["selection"] for a,r in rows.items()}
    s = sels["SS"]
    require(len({(x["query_z"],x["ref_z"],x["ref_pixels"]) for x in sels.values()})==1,"changed source")
    for a in w.ARMS:
        t = sels[a]
        r,q = sels[a[0]*2],sels[a[1]*2]
        roll = a.endswith("-roll")
        require(t["bg_sha"]==s["bg_sha"] and t["canonical_sha"]==r["raw_sha"]
                and (t["raw_sha"]!=r["raw_sha"])==roll and (t["row_hashes"][0]!=r["row_hashes"][0])==roll
                and t["row_hashes"][2]==q["row_hashes"][2], "changed background or ineffective intervention")
        if roll:
            require(t["pos_sha256"]==r["pos_sha256"] and t["embeds_sha256"]!=r["embeds_sha256"],"roll")
    if s["overlap"]<24:
        require(len({sels[a]["embeds_sha256"] for a in w.ARMS})==6, "inert layout")
    for a,row in rows.items():
        if "reused_from" in row:
            b = row["reused_from"]
            require(b!=a and "reused_from" not in rows[b] and row["seconds"]==0 and same(row,rows[b])
                    and all(sels[a][k]==sels[b][k] for k in ("embeds_sha256","pos_sha256")), "invalid reuse")


def run(args):
    sample = Sample(args.source.resolve(strict=True))
    names = w.arms(args.model,sample.manifest_sha256)
    pairs = {p["pair_id"]:p for p in selected(sample,args.pairs)}
    questions = {q["question_id"]:q for q in sample.questions if q["pair_id"] in pairs}
    out = args.out.resolve()
    require(not out.exists() and not out.is_relative_to(sample.run) and not any(out.is_relative_to(w.owner(sample)/n)
            for n in ("dataset","work","cache","provenance","config")), "unsafe output")
    old,files = history(sample,questions,args.model)
    lm = ad.tokenizer() if args.model=="ad" else native.tokenizer()
    preds,geo = defaultdict(dict),defaultdict(dict)
    missing,shards,refs,views = set(pairs),{},{},{}
    for shard in args.runs:
        ids,path,proof,att = shard_info(shard.resolve(strict=True),sample,args.model)
        require(set(ids)<=missing, "duplicate or foreign pair")
        missing.difference_update(ids)
        first = pairs[ids[0]]["normal"]["view_id"]+"::binary"
        endpoint = "ad-paired" if args.model=="ad" else "q16.pool"
        require(proof["arm"]==endpoint and proof["question_id"]==first and same(proof,old[endpoint][first])
                and proof["answer"]==old[endpoint][first]["answer"], "baseline replay")
        shards[str(path)] = att
        count = 0
        with path.open() as f:
            for pid in ids:
                ref = pairs[pid]["support"]["R1"]
                for side,item in sample.sides(pairs[pid]):
                    view = item["view_id"]
                    cached,info = w.cache(sample,ref,item)
                    cells,anchors = independent(cached["dev"])
                    query = {}
                    if args.model=="qwen":
                        info["query_z"] = tensor_digest(cached["z"])
                        by_layout = {k:tensor_digest(cached["z"][v]) for k,v in cells.items()}
                        query = {a:by_layout[a[1]] for a in names}
                    data = cells,anchors,info,query
                    fixed = {}
                    for q in sample.questions_of(view):
                        qid,group = q["question_id"],{}
                        for a in names:
                            row = json.loads(f.readline())
                            count += 1
                            require(row["key"]==[a,"base",qid] and row["arm"]==a and row["fingerprint"]==att["meta"],
                                    "missing, duplicate or out-of-order key")
                            sel = row["selection"]
                            preds[a][qid] = verify_row(row,q,args.model,lm,data)
                            geo[a][view] = sel["query_cells"]
                            require(refs.setdefault(ref,sel["ref_pixels"])==sel["ref_pixels"],"support pixels")
                            invariant = {k:v for k,v in sel.items() if k not in
                                         ("embeds_sha256","pos_sha256","template_sha256","endpoint")}
                            require(fixed.setdefault(a,invariant)==invariant,"visual rows changed across tasks")
                            group[a] = row
                        verify_group(group)
                    views[view] = dict(pair_id=pid,role=side,view_id=view,overlap=fixed["SS"]["overlap"],
                                       same=int(cells["S"]==cells["W"]),source_hash=info["source_hash"])
            require(not f.read() and count==att["rows"],"extra records or count mismatch")
    require(not missing,"missing pairs")
    for a,rows in old.items():
        if a=="ad-paired":
            continue
        for qid,row in rows.items():
            inp = row["input"]
            z = score.join(row,questions[qid])
            z["budget"] = inp["rows_ref"],inp["rows_query"]
            preds[a][qid] = z
            geo[a][z["view"]] = row["selection"]["query_cells"]
            if a in (w.H24,"late24.avg64"):
                require(geo[a][z["view"]]==geo["SS"][z["view"]], "H24 differs from baseline")
    require(len(preds)==8 and all(x.keys()==questions.keys() for x in preds.values()),"incomplete endpoint")
    from .inc_window_stats import report
    tables = report(preds,pairs,sample.items,geo)
    tables["views"] = list(views.values())
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in tables.items():
        emit(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(source=str(sample.run),manifest=sample.manifest_sha256,cohort=digest(args.pairs),
               model=args.model,n=len(pairs),questions=len(questions),arms=list(preds),generated=list(names),
               shards=shards,baseline_files=files,scorer=digest(score.__file__),checker=digest(__file__),
               stats=digest(Path(__file__).with_name("inc_window_stats.py")),
               sha={p.name:digest(p) for p in out.glob("*.csv")}))
    print(out,len(pairs),"pairs",len(questions),"questions",len(preds),"arms")


if __name__=="__main__":
    run(w.arguments(check=True))

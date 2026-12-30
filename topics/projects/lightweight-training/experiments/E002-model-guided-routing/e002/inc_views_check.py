"""P5 CPU audit. Aligned real generations and fixed-I-gate diagnostics stay separate."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import math
from statistics import mean

import numpy as np
import torch

from . import inc_views as w
from .config import EOS, digest
from .images import resized_digest
from .inc_cross import read, require
from .inc_cross_check import positions
from .inc_mirror import QUADS, VIEWS, flipped, label, source_image
from .inc_mirror_check import aggregate
from .inc_order_check import validate_answer
from .inc_parent import emit
from .inc_place import VARIANTS, records, vote
from .inc_search import signal
from .inc_vote import predictions
from .main_table import LETTER_TOKENS
from .runlog import tensor_digest, write_json
from .scoring import NONE, parse

REFS = ("raw","h24","g24","mirrors","mirrors+g24")
IDENTITY = ("question_id","view_id","pair_id","role","camera","product","kind","small_batch","defect_code","area_bin")


def verify_shard(sample,shard):
    root,wave = sample.run.parent,shard.parent.name
    queue,snap = root/f"config/{wave}.queue.json",root/f"provenance/{wave}/source.json"
    cfg,files = read(queue),read(snap)["files"]
    job, = [j for j in cfg["jobs"] if j["run"]==str(shard)]
    split = shard/"pairs.json"
    ids = w.pair_list(split)
    cmd = ["e002.inc_views","--source",str(sample.run),"--pairs",str(split)]
    latest = read(shard/"logs/latest.json")
    spec = shard/"provenance/views.json"
    meta,fp = read(spec),digest(spec)
    # The generation fingerprint includes the original CPU reader. Preserve its
    # pinned version while auditing the exact worker and all other modules.
    expected=w.metadata(sample,split)
    checker="e002/inc_views_check.py"
    legacy="50a600f4d87a152b8700566acb569ba30c68b1c3ab514014a95abdddccd83034"
    if files[checker]==legacy:
        expected["source_files"][checker]=legacy
    require(shard.parent.parent==root/"work" and cfg["stage"]==wave and cfg["run"]==str(root)
            and digest(snap)==cfg["source_hash"] and latest["passed"] and latest["code"]==0
            and latest["name"]==job["name"]==shard.name and latest["stage"]==wave
            and latest["argv"][-len(cmd):]==cmd==job["cmd"] and job["n"]==len(ids)
            and meta==expected and meta["manifest"]==job["data_sha256"]
            and meta["pairs_sha"]==job["pairs_sha256"] and all(files[k]==v for k,v in meta["source_files"].items()),
            "shard command, input or source changed")
    path,timing = shard/"answers/views.jsonl",shard/"logs/timing.jsonl"
    events = list(records(timing))
    end = events[-1]
    require(end["name"]=="inc-views" and end["event"]=="end" and end["status"]=="passed"
            and end["fingerprint"]==fp and end["notes"]["answers_sha"]==digest(path),"unverified answers")
    proof = dict(queue=digest(queue),snapshot=digest(snap),metadata=fp,pairs=digest(split),timing=digest(timing),
                 answers=end["notes"]["answers_sha"],rows=end["notes"]["expected"],latest=latest,
                 attempts=[e for e in events if e["event"]=="end"])
    return ids,path,proof


def pixel_check(sample,item,rows,field):
    raw = source_image(sample.data/item["image"])
    for v,row in rows.items():
        info = row["selection"][field]
        require(info["original"]==item["rgb_sha256"] and info["transformed"]==resized_digest(flipped(raw,v))
                and all(len(bytes.fromhex(info[k]))==32 for k in ("pixels","z")),"wrong RGB view")
    require(len({row["selection"][field]["pixels"] for row in rows.values()})==4,"inert flip")


def verify_row(row,q,k,v,parent,first):
    s,p = row["selection"],parent["selection"]
    require(row["status"]=="passed" and row["test"]=="inc-views" and row["key"]==[q["question_id"],k,v]
            and row["arm"]==v and row["variant"]==k and row["support"]=="R1" and row["menu"]==q["menu"]
            and row["asked_id"]==parent["asked_id"]==q.get("asked_id",q["question_id"])
            and row["body_sha256"]==parent["body_sha256"]==hashlib.sha256(q["body"].encode()).hexdigest()
            and all(row[x]==q[x] for x in IDENTITY) and set(q["menu"].values())==set((*QUADS,NONE)),
            "question identity or menu")
    validate_answer(row,q)
    dev = s["deviation"]
    require(len(dev)==576 and all(math.isfinite(d) for d in dev)
            and sorted(range(576),key=lambda i:(-dev[i],i))[:24]==s["ranked"],"wrong H24 ranking")
    cells = torch.tensor(sorted(s["ranked"]))
    inp = row["input"]
    anchors,pos = positions(cells,64,inp["length"])
    hashes = s["row_hashes"]
    require(inp==dict(parent["input"],query_index=(593+cells).tolist()) and inp["rows_ref"]==64
            and inp["rows_query"]==24 and inp["length"]==inp["text_tokens"]+88
            and s["query_cells"]==cells.tolist() and s["ref_anchors"]==anchors.tolist()
            and s["template_sha256"]==p["template_sha256"] and s["pos_sha256"]==tensor_digest(pos)
            and len(hashes)==4 and all(len(bytes.fromhex(h))==32 for h in hashes)
            and hashes[1::2]==[tensor_digest(anchors),tensor_digest(cells)]
            and s["source_hash"]==p["source_hash"] and s["support_view_id"]==p["support_view_id"],"layout")
    a = row["answer"]
    require(a["decode_first"]==(int(pos.max())+1 if a["steps"]>1 else None)
            and (a["ids"][-1] in EOS)==(a["stop"]=="eos")
            and a["first_in_candidates"]==(a["first_token"] in [LETTER_TOKENS[x] for x in q["menu"]]),
            "decode position, stop or first token")
    if v=="I":
        require(w.same(row,parent) and row["truth_semantic"]==q["truth_semantic"]
                and all(s[x]==p[x] for x in ("row_hashes","pos_sha256","query_cells","ref_anchors")),
                "I endpoint")
    else:
        require("truth_semantic" not in row and "truth_letter" not in row,"mirror carries truth")
    if v=="I" and not first:
        require(row["reused_from"]==parent["key"] and row["seconds"]==0.,"wrong reuse")
    else:
        require("reused_from" not in row and row["seconds"]>=0.,"must generate")


def decode(row):
    menu = row["menu"]
    a = row["answer"]
    letter = parse("location",a["text"],menu)
    lib = next((l for l in menu if LETTER_TOKENS[l]==a["library_token"]),None)
    return dict(actual=menu.get(letter,"invalid"),letter=letter,library_first=menu.get(lib,"invalid"),
                tie=int(a["bf16_tie"]),library_changed=int(a["first_token"]!=a["library_token"]),
                scores={menu[l]:z for l,z in row["scores"].items()})


def diagnose(views,f):
    # Reuse P4 verbatim, including the order used to break ties. Only the score
    # average changes for the two cheap sensitivity checks. The votes use I once.
    one = views["I"]
    require(one["actual"] in (*QUADS,NONE),"invalid native gate")
    scores = {v:z["scores"] for v,z in views.items()}
    base = dict(one,forced=max(QUADS,key=one["scores"].get),vote=vote(w.topk_stable(f["dev"][w.TAP],24))[0])
    choices = predictions({"I":base,"c":aggregate(scores,one["actual"])},f)
    for v in ("H","V"):
        aligned = {q:mean((scores["I"][q],scores[v][label(q,v)])) for q in QUADS}
        c = dict(scores=aligned,forced=max(QUADS,key=aligned.get))
        for key,y in predictions({"I":base,"c":c},f).items():
            if key.startswith("mirrors"):
                choices[key.replace("mirrors","I"+v)] = y
    return {arm:(choice,choice if one["actual"] in QUADS else NONE) for arm,choice in choices.items()}


def inspect(sample,pair,item,rows,old,first,references):
    prompts = {k:q for k in VARIANTS for q in w.asked_questions(sample,item,k) if q["kind"]=="location"}
    q = prompts["base"]
    qid,ref = q["question_id"],pair["support"]["R1"]
    f = w.cached(sample,item,ref,old[qid,"base"]["selection"],"cpu")
    orig = rows["base"]["I"]["selection"]
    require(orig["deviation"]==f["dev"][w.TAP].tolist() and orig["query_pixels"]["z"]==tensor_digest(f["z"])
            and orig["query_pixels"]["pixels"]==f["pixels_sha256"] and orig["ref_pixels"]["z"]==f["ref_z"]
            and orig["support_view_id"]==ref and orig["row_hashes"][2]==tensor_digest(f["z"][orig["query_cells"]]),
            "I cache mismatch")
    pixel_check(sample,item,rows["base"],"query_pixels")
    if ref not in references:
        pixel_check(sample,sample.support_rows[ref],rows["base"],"ref_pixels")
    g = w.topk_stable(signal(f,"g24"),24)
    info = dict(pair_id=q["pair_id"],question_id=qid,role=q["role"],product=q["product"],camera=q["camera"],
                batch=pair["batch"],code=q["defect_code"],area=q["area_bin"],truth=q["truth_semantic"])
    gens,cases = [],[]
    h = vote(orig["ranked"])
    gv = vote(g)
    for k,prompt in prompts.items():
        views = {}
        for v,row in rows[k].items():
            verify_row(row,prompt,k,v,old[qid,k],first)
            sel = row["selection"]
            both = rows["base"][v]["selection"]
            require(sel==dict(both,template_sha256=sel["template_sha256"],pos_sha256=sel["pos_sha256"]),
                    "selection changed across menus")
            refdata = sel["ref_pixels"],sel["row_hashes"][:2]
            require(references.setdefault(ref,{}).setdefault(v,refdata)==refdata,"R1 changed across items")
            views[v] = decoded = decode(row)
            y = label(decoded["actual"],v)
            gens.append(dict(info,variant=k,view=v,aligned=y,correct=int(y==info["truth"]),
                             reused=int("reused_from" in row),steps=row["answer"]["steps"],seconds=row["seconds"],
                             **{x:a for x,a in decoded.items() if x!="scores"}))
        pred = diagnose(views,f)
        raw = views["I"]["actual"]
        require(gv[0]==pred["g24"][0] and h[0]==pred["h24"][0],"vote disagreement")
        for arm,(forced,gated) in pred.items():
            correct = int(gated==info["truth"])
            delta = {ref+"_delta":correct-int((raw if ref=="raw" else pred[ref][1])==info["truth"]) for ref in REFS}
            passes = 4 if arm.startswith("mirrors") else 2 if arm.startswith(("IH","IV")) else 1
            cases.append(dict(info,variant=k,arm=arm,raw=raw,forced=forced,gated=gated,views=passes,**delta,
                              forced_correct=int(forced==info["truth"]),correct=correct,h24_votes=h[1],g24_votes=gv[1]))
    return gens,cases


def groups(rows,*keys):
    bins = defaultdict(list)
    for r in rows:
        bins[tuple(r[k] for k in keys)].append(r)
    for values,x in sorted(bins.items()):
        yield dict(zip(keys,values)),x


def distribution(values,prefix):
    c = Counter(values)
    return {prefix+q:c[q] for q in (*QUADS,NONE,"invalid")}


def summarize(cases,*extra):
    index = {(c["question_id"],c["variant"],c["arm"]):c for c in cases}
    require(len(index)==len(cases),"duplicate diagnosis")
    for head,rs in groups(cases,"role","variant","arm",*extra):
        n = len(rs)
        out = dict(head,n=n,raw=sum(r["raw"]==r["truth"] for r in rs),
                   forced=sum(r["forced_correct"] for r in rs),gated=sum(r["correct"] for r in rs),
                   **distribution([r["gated"] for r in rs],"gated_"),
                   **distribution([r["forced"] for r in rs],"forced_"))
        for ref in REFS:
            gain = loss = 0
            delta = Counter()
            for r in rs:
                y = r["raw"] if ref=="raw" else index[r["question_id"],r["variant"],ref]["gated"]
                d = r["correct"]-int(y==r["truth"])
                delta[r["product"]] += d
                gain += d>0
                loss += d<0
            require(sum(delta.values())==gain-loss,"flips")
            out.update({ref+"_"+k:v for k,v in dict(gain=gain,loss=loss,net=gain-loss,pp=100*(gain-loss)/n,
                       up=sum(v>0 for v in delta.values()),down=sum(v<0 for v in delta.values()),
                       without_best=gain-loss-max(delta.values())).items()})
        yield out


def paired(rs,key):
    b,s = [{r["question_id"]:r for r in rs if r["variant"]==k} for k in VARIANTS]
    require(b.keys()==s.keys() and len(rs)==2*len(b),"incomplete menu pair")
    for qid,r in b.items():
        require(r["truth"]==s[qid]["truth"],"menu truth")
        yield r[key],s[qid][key],r["truth"]


def stability(rows,method,key):
    for head,rs in groups(rows,"role",method):
        vals = list(paired(rs,key))
        yield dict(head,reading=key,n=len(vals),same=sum(a==b!="invalid" for a,b,t in vals),
                   both_correct=sum(a==b==t for a,b,t in vals),base_only=sum(a==t!=b for a,b,t in vals),
                   shift_only=sum(b==t!=a for a,b,t in vals),
                   gate_flip=sum((a==NONE)!=(b==NONE) for a,b,t in vals),
                   both_concrete=sum(a in QUADS and b in QUADS for a,b,t in vals),
                   concrete_flip=sum(a!=b and a in QUADS and b in QUADS for a,b,t in vals))


def generations(rows):
    orig = {(r["question_id"],r["variant"]):r["correct"] for r in rows if r["view"]=="I"}
    for head,rs in groups(rows,"role","variant","view"):
        delta = [r["correct"]-orig[r["question_id"],r["variant"]] for r in rs]
        yield dict(head,n=len(rs),aligned_correct=sum(r["correct"] for r in rs),
                   gain=delta.count(1),loss=delta.count(-1),net=sum(delta),
                   **{k:sum(r[k] for r in rs) for k in ("reused","tie","library_changed")},
                   **distribution([r["actual"] for r in rs],"raw_"),
                   **distribution([r["aligned"] for r in rs],"aligned_"))


def intervals(products):
    # All contrasts reuse the same product draws and each product's actual number of valid V labels.
    for head,rs in groups([r for r in products if r["role"]=="visible"],"variant","arm"):
        rs = sorted(rs,key=lambda r:r["product"])
        n = np.array([r["n"] for r in rs])
        draw = np.random.default_rng(42).integers(len(n),size=(4000,len(n)))
        for ref in REFS:
            d = np.array([r[ref+"_net"] for r in rs])
            lo,hi = np.percentile(100*d[draw].sum(1)/n[draw].sum(1),[2.5,97.5])
            yield dict(head,reference=ref,n=int(n.sum()),net=int(d.sum()),pp=100*d.sum()/n.sum(),
                       lo_pp=lo,hi_pp=hi)


def question_block(stream,qid):
    """The worker interleaves menus inside views. Never infer a key by order."""
    table={k:{} for k in VARIANTS}
    for _ in range(len(VIEWS)*len(VARIANTS)):
        row=next(stream,None)
        require(row is not None,"short view block")
        rid,k,v=row["key"]
        require(rid==qid and k in table and v in VIEWS and v not in table[k],"wrong or duplicate view key")
        table[k][v]=row
    require(all(set(rows)==set(VIEWS) for rows in table.values()),"incomplete menu")
    return table


def collect(sample,pairs,runs,old):
    missing = set(pairs)
    refs,shards,gens,cases = {},{},[],[]
    for run in runs:
        shard = run.resolve(strict=True)
        ids,path,proof = verify_shard(sample,shard)
        require(set(ids)<=missing,"duplicate or unexpected shard")
        missing.difference_update(ids)
        shards[str(shard)] = proof
        stream = iter(records(path))
        start = len(gens)
        for pid in ids:
            pair = pairs[pid]
            for side,item in sample.sides(pair):
                if not any(q["kind"]=="location" for q in sample.questions_of(item["view_id"])):
                    continue
                rows = question_block(stream,item["view_id"]+"::location")
                require(all(r["fingerprint"]==proof["metadata"] for group in rows.values() for r in group.values()),
                        "wrong row fingerprint")
                actual,diag = inspect(sample,pair,item,rows,old,pid==ids[0] and side=="normal",refs)
                gens.extend(actual)
                cases.extend(diag)
        part = gens[start:]
        require(next(stream,None) is None and len(part)==proof["rows"],"unexpected records")
        count = proof["attempts"][-1]["counts"]
        if len(proof["attempts"])==1 and not count["previous"]:
            new = [r for r in part if not r["reused"]]
            items = len(part)//8
            require(count["generated_tokens"]==sum(r["steps"] for r in new)
                    and count["generations"]==len(new)==items*6+2 and count.get("reused",0)==len(part)-len(new)
                    and count["records"]==len(part) and count["witness"]==2 and count["cache_hits"]==items
                    and count["local_matches"]==count["query_vision"]==items*3+1 and count["global_matches"]==1
                    and count["ref_vision"]==len(ids)*4 and count["vision_passes"]==len(ids)*4+items*3+1,
                    "ledger inconsistent")
    require(not missing and {(r["question_id"],r["variant"]) for r in gens}==set(old),"incomplete pairs")
    return shards,gens,cases


def run(args):
    sample = w.Sample(args.source.resolve(strict=True))
    pairs = {p["pair_id"]:p for p in w.selected(sample,args.pairs)}
    out = args.out.resolve()
    require(out.is_relative_to(sample.run.parent/"summary") and not out.exists(),"unsafe summary path")
    require(len(pairs)==360 and set(pairs)=={p["pair_id"] for p in sample.pairs},"P5 requires all X pairs")
    old = w.parents(sample,set(pairs))
    missing = {p["pair_id"] for p in sample.gaps if p["kind"]=="location" and p["role"]=="visible"}
    require(len(missing)==32 and Counter(r["role"] for r in old.values())=={"visible":656,"normal":720}
            and set(pairs)-{r["pair_id"] for r in old.values() if r["role"]=="visible"}==missing,"X gaps")
    shards,gens,cases = collect(sample,pairs,args.runs,old)
    require(len(gens)==5504 and len(cases)==1376*14,"incomplete output")
    require(all((r["gated"]==NONE)==(r["raw"]==NONE) for r in cases),"gate changed")
    products = list(summarize(cases,"product"))
    tables = dict(cases=cases,main=list(summarize(cases)),products=products,batches=list(summarize(cases,"batch")),
                  stability=[r for key in ("gated","forced") for r in stability(cases,"arm",key)],
                  bootstrap=list(intervals(products)),generations=gens,generated=list(generations(gens)),
                  generated_stability=list(stability(gens,"view","aligned")))
    cost = Counter()
    for proof in shards.values():
        for event in proof["attempts"]:
            cost.update(event["counts"])
            cost["ledger_seconds"] += event["seconds"]
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in tables.items():
        emit(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(status="passed",reader=digest(__file__),pairs=len(pairs),normal_only=sorted(missing),
        source=str(sample.run),manifest=sample.manifest_sha256,pairs_sha=digest(args.pairs),shards=shards,
        parent_audit=digest(sample.run.parent/"summary/x3/audit.json"),cost=dict(cost),
        accepted=dict(rows=len(gens),reused=sum(r["reused"] for r in gens),
                      generated_tokens=sum(r["steps"] for r in gens if not r["reused"]),
                      answer_seconds=sum(r["seconds"] for r in gens)),
        definitions=dict(generated="Actual answer per view, inverse-flipped for alignment. Only I has task labels.",
           diagnostic="Score-only, keep actual I none/concrete gate for each menu. Forced ignores gate.",
           mirrors="Mean aligned log scores for I,H,V,HV. IH/IV average I with one mirror. Votes always use I once.",
           cost="Per menu 88 visual rows and two full towers per view before reuse. Ledger counts actual work across menus. g24 requires whole-support search from the I cache. Times are accounting only.",
           net="Paired gated gains minus losses. Raw reference is I generation. Forced normals have no correct quadrant.",
           bootstrap="Paired product resampling, 4000 draws seed 42. Descriptive percentile intervals in pp on V."),
        sha={p.name:digest(p) for p in out.glob("*.csv")}))
    print(len(gens),"generation records,",len(cases),"diagnoses",dict(cost))


if __name__=="__main__":
    run(w.arguments(check=True))

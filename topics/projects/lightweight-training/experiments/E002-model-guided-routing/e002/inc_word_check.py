"""H3 CPU acceptance. Validate the X cohort, J8 endpoints, all answers and traces.

Full-head reductions come from the worker. Recompute one 24-cell distribution
per layer in NumPy from its logged QK scores, independently of the torch operator.
"""
from collections import Counter
from functools import lru_cache
import json
import math

import numpy as np

from . import inc_label_grid_check as j8, inc_word_read as worker
from .cohort import Sample
from .config import digest
from .inc_camera_inputs import token
from .inc_counterpart_check import answer, tokenizer
from .inc_label_inputs import MENUS, inputs, read, require
from .inc_parent import emit
from .inc_relay import selected
from .inc_word_attention import ARMS, GAINS, LAYERS
from .main_table import candidates
from .questions import NONE, TYPE_OPTIONS
from .runlog import write_json


@lru_cache(maxsize=256)
def boundaries(lm,body,order):
    """Rebuild each whole line from the left, independent of phrase searches."""
    full = lm.ids_for(lm.template(body),[576,576])
    spans = lm.text_spans(full,body)
    cursor = int(spans.options[0])
    result = []
    for letter,code in zip("ABCDEFGHI",order,strict=True):
        phrase = TYPE_OPTIONS[code]
        line = lm.tok.encode(f"{letter}. {phrase}\n", add_special_tokens=False)
        require(full[0,cursor:cursor+len(line)].tolist()==line and lm.tok.decode(line[:1])==letter
                and lm.tok.decode(line[1:2])=="." and lm.tok.decode(line[2:-1])==" "+phrase
                and lm.tok.decode(line[-1:])=="\n", "token boundary")
        if code!=NONE:
            start = cursor-(1152-88)
            result.append(dict(letter=letter,code=code,dot=start+1,end=start+len(line)-2,tokens=line[1:-1]))
        cursor += len(line)
    require(len(result)==8 and cursor==int(spans.options[-1])+2, "menu extent")
    return result


def softmax(x):
    # Preserve the worker's FP32 logit operations, then independently normalise in FP64.
    x = x.astype(np.float64)
    weights = np.exp(x-x.max())
    return weights/weights.sum()


def probe(z,arm):
    layer = z["layer"]
    data = np.asarray(z["probe"],dtype=np.float32)
    require(data.shape==(6,24) and np.isfinite(data).all() and z["witness"]==[(5*layer)%28,(3*layer)%8],
            "invalid probability witness")
    a,b,pos,stock,target,weights = data
    mass = weights.sum()
    p = softmax(a)
    require(0<=mass<=1+1e-6 and np.min(data[3:])>=0 and np.max(abs(p-stock))<1e-6
            and np.max(abs(p*mass-weights))<1e-6 and abs(target.sum()-1)<1e-6, "stock or mass")
    if arm=="shuffle":
        require(z["gain"] in GAINS, "shuffle gain")
        order = np.argsort(a,kind="stable").reshape(-1,4)
        moved = np.empty_like(a)
        moved[order] = (a-b)[np.roll(order,1,axis=1)]
        desired = abs(softmax(2*a-b)-p).sum()/2
        shuffled = softmax(a+z["gain"]*moved)
        dist = abs(shuffled-p).sum()/2
        require(dist>=desired-2e-6 or z["gain"]==GAINS[-1], "premature shuffle stop")
        if z["gain"]>1:
            before = softmax(a+(z["gain"]//2)*moved)
            require(abs(before-p).sum()/2<=desired+2e-6, "skipped shuffle gain")
        predicted = p+min(1.,desired/max(dist,1e-30))*(shuffled-p)
    else:
        require(z["gain"]==1, "unexpected gain")
        predicted = softmax(dict(SS=a,contrast=2*a-b,sharp=2*a,remove=b,phase=2*a-pos)[arm])
    d = abs(target-stock).sum()/2
    require(np.max(abs(target-predicted))<3e-6 and d<=z["tv_max"]+1e-6
            and d*mass<=z["moved_max"]+1e-6 and mass<=z["mass_max"]+1e-6, "wrong witness intervention")


def verify_trace(trace,arm):
    require([z["layer"] for z in trace]==list(LAYERS), "incomplete H3 trace")
    for z in trace:
        require(all(math.isfinite(x) and x>=0 for k,x in z.items() if k not in ("initial","probe","witness"))
                and z["rope_error"]==z["leak"]==0 and max(z[k] for k in
                    ("mass_error","stock_error","cond_error"))<1e-6, "invalid numerics or causality")
        require(z["tv"]<=z["tv_max"]+1e-6<=1+2e-6 and z["mass"]<=z["mass_max"]+1e-6<=1+2e-6
                and z["moved"]<=z["moved_max"]+1e-6<=z["mass_max"]+2e-6
                and z["moved"]<=min(z["tv"],z["mass"])+1e-6
                and z["moved_goal"]<=min(z["tv_goal"],z["mass"])+1e-6 and z["tv_goal"]<=1+1e-6
                and abs(z["tv_goal"]-z["tv"]-z["tv_mae"])<2e-6
                and abs(z["moved_goal"]-z["moved"]-z["moved_mae"])<2e-6
                and z["tv_mae"]<=z["tv_error"]+1e-6 and z["moved_mae"]<=z["moved_error"]+1e-6
                and z["moved_error"]<=z["tv_error"]+1e-6 and z["underdose"]<=224
                and 1<=z["mean_gain"]<=max(GAINS), "dose or mass bounds")
        require(z["changed_rows"]<=8 and z["changed_rows"]<=z["changed_heads_rows"]<=28*z["changed_rows"]
                and (z["gap"]>0)==(z["changed_rows"]>0)
                and abs(z["gap"]-z["update_max"])<=z["rounding"]+2e-6, "BF16 update")
        if arm!="shuffle":
            require(z["tv_error"]==z["underdose"]==0 and z["mean_gain"]==1, "unexpected gain matching")
        if arm=="SS":
            require(z["tv_max"]==z["moved_max"]==z["gap"]==0, "identity intervention changed output")
        require((isinstance(z["initial"],str) and len(z["initial"])==64) if z["layer"]==15
                else z["initial"] is None, "initial state hash")
        probe(z,arm)


def shard(sample,folder,proof):
    root = sample.run.parent
    wave = folder.parent.name
    require(folder.parents[1]==root/"work", "foreign run")
    split = folder/"pairs.json"
    batch = selected(sample,split)
    meta = folder/"provenance/word-read.json"
    m,fp = read(meta),digest(meta)
    cfg = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    files,queue = read(snap)["files"],read(cfg)
    job, = [j for j in queue["jobs"] if j["run"]==str(folder)]
    cmd = ["e002.inc_word_read","--source",str(sample.run),"--pairs",str(split)]
    latest = read(folder/"logs/latest.json")
    end = json.loads((folder/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = folder/"answers/word-read.jsonl"
    sha = digest(path)
    n = 24*len(batch)
    require(queue["stage"]==wave and queue["run"]==str(root) and queue["source_hash"]==digest(snap)
            and job["cmd"]==cmd==latest["argv"][-len(cmd):] and job["name"]==folder.name==latest["name"]
            and latest["passed"] and latest["code"]==0 and latest["stage"]==wave
            and job["n"]==len(batch) and job["pairs_sha256"]==m["pairs_sha"]
            and job["data_sha256"]==sample.manifest_sha256 and m==worker.metadata(sample,split,proof)
            and all(files[k]==v for k,v in m["files"].items())
            and end["event"]=="end" and end["status"]=="passed" and end["fingerprint"]==fp
            and end["notes"]==dict(expected=n,answers_sha=sha,parent=worker.AUDIT),
            "shard provenance or completion")
    return batch,path,dict(source=digest(snap),queue=digest(cfg),meta=fp,pairs_sha=digest(split),
                           rows=n,sha256=sha,first=batch[0]["pair_id"])


def layout(lm,q,p,donor,data,prev):
    a = data["choices"]["a"]
    cells = a["cells"]
    rid = p["support"]["R1"]
    require(a["donor"]==rid and data["qid"]==q["view_id"]+"::binary"
            and cells==sorted(sorted(range(576),key=lambda i:(-a["dev"][i],i))[:24]), "wrong cells")
    sel,inp = j8.layout(lm,"qwen",q,"SS",cells)
    sel.update(menu_pair_id=donor,support="R1",support_view_id=rid,selector_sha=token(data),
               query_pixels=data["query_pixels"],comparison="absent")
    old = prev["selection"]
    require(all(old[k]==v for k,v in sel.items()) and inp==prev["input"]
            and old["row_hashes"][2]==a["selected_z"], "J8 input layout")
    return boundaries(lm,q["body"],tuple(q["menu"].values()))


def verify(r,key,fp,prev,link,plan,first,base,lm):
    arm,m,qid = key
    replay = arm=="SS" and first
    reuse = arm=="SS" and not first
    require(r["key"]==list(key) and r["arm"]==arm and r["variant"]==m and r["question_id"]==qid
            and r["status"]=="passed" and r["test"]=="inc-word-read" and r["fingerprint"]==fp
            and r["readers"]==plan and r["replay"]==replay and r["parent"]==link and r["seconds"]>=0
            and all(r[k]==prev[k] for k in ("body_sha256","asked_id","input","selection","model","support",
                "kind","defect_code","small_batch","role","pair_id","view_id","product","camera","area_bin",
                "truth_semantic","truth_letter")), "H3 input, arm, reader or parent mismatch")
    if arm=="SS":
        require(all(r[k]==prev[k] for k in ("scores","answer","margin")), "SS endpoint answer")
    if reuse:
        require(r["reused_from"]==prev["key"] and r["seconds"]==r["extra_macs"]==0 and r["trace"]==[],
                "bad reuse")
    else:
        require("reused_from" not in r and r["extra_macs"]==7*28*8*128*(2*r["input"]["length"]+72),
                "wrong cost or provenance")
        verify_trace(r["trace"],arm)
    return answer(r,lm,base)


def case(r,z,code,p,v,path,line,coverage):
    qid = r["question_id"]
    s = r["selection"]
    first = dict(zip(candidates(dict(kind="type",options=z["menu"])),z["menu"])).get(z["first"])
    return dict(arm=r["arm"],model="qwen",menu=r["variant"],role=r["role"][0].upper(),product=p["product"],
                camera=p["camera"],pair_id=p["pair_id"],batch=p["batch"],code=code,bin=v["area_bin"],
                question_id=qid,menu_pair_id=s["menu_pair_id"],truth=r["truth_semantic"],truth_letter=z["letter"],
                coverage=coverage,path=str(path),line=line,replay=int(r["replay"]),reused=int("reused_from" in r),
                **j8.semantic(z,code),first_token=z["first"],first_letter=first,first_invalid=int(first is None),
                first_correct=int(first==z["letter"]),library_token=z["library"],extra_macs=r["extra_macs"],
                seconds=r["seconds"],steps=z["steps"])


def run(source,runs,out):
    sample = Sample(source.resolve(strict=True))
    out = out.resolve()
    require(not out.exists() and out.parent==sample.run.parent/"summary", "unsafe output")
    donors,qs,coords,proof = inputs(sample)
    old = worker.originals(sample,qs,proof)
    lm = tokenizer("qwen")
    missing = set(donors)
    counts = Counter()
    shards,cases,traces,readers = {},[],[],[]
    for folder in runs:
        batch,path,evidence = shard(sample,folder.resolve(strict=True),proof)
        shards[str(path)] = evidence
        with path.open() as stream:
            line = 0
            for i,p in enumerate(batch):
                pid = p["pair_id"]
                require(pid in missing, "missing or duplicate pair")
                missing.remove(pid)
                donor = donors[pid]
                src = sample.by_question[sample_pair_view(sample,donor)+"::type"]
                order = list(src["menu"].values())
                v = sample.items[p["visible"]["view_id"]]
                code = v["defect_code"]
                cov = np.asarray(v["coverage"],float).ravel()
                require(cov.shape==(576,) and np.isfinite(cov).all() and cov.min()>=0 and cov.sum()>0, "coverage")
                for side,item in sample.sides(p):
                    qid = item["view_id"]+"::type"
                    data = coords[item["view_id"]+"::binary"]
                    for m,q in qs[qid].items():
                        require(list(q["menu"].values())==(order if m=="base" else order[1:]+order[:1])
                                and q["menu"][q["truth_letter"]]==q["truth_semantic"]==(code if side=="visible" else NONE),
                                "menu or truth")
                        prev,link = old[m,qid]
                        plan = layout(lm,q,p,donor,data,prev)
                        readers.extend(dict(menu=m,question_id=qid,**z) for z in plan)
                        cells = prev["selection"]["query_cells"]
                        coverage = float(cov[cells].sum()/cov.sum()) if side=="visible" else None
                        initials = set()
                        for arm in ARMS:
                            line += 1
                            r = json.loads(next(stream))
                            z = verify(r,(arm,m,qid),evidence["meta"],prev,link,plan,i==0,qs[qid]["base"],lm)
                            counts["replays" if r["replay"] else "reused" if "reused_from" in r else "new"] += 1
                            cases.append(case(r,z,code,p,v,path,line,coverage))
                            for layer in r["trace"]:
                                if layer["layer"]==15:
                                    initials.add(layer["initial"])
                                traces.append(dict(arm=arm,menu=m,question_id=qid,role=side[0].upper(),code=code,
                                    **{k:x for k,x in layer.items() if k not in ("probe","witness","initial","gain")}))
                        require(len(initials)==1, "different initial SDPA or QK inputs across arms")
            require(not stream.read().strip(), "unexpected extra rows")
    require(not missing and len(cases)==8640 and counts["new"]==7200 and counts["replays"]==4*len(shards)
            and counts["reused"]==1440-4*len(shards) and len(traces)==7*(7200+4*len(shards))
            and {r["arm"] for r in traces if r["changed_rows"]>0}==set(ARMS[1:]), "incomplete or inert H3")
    out.mkdir(exist_ok=False)
    hashes = {}
    for name,rows in (("cases.csv",cases),("trace.csv",traces),("readers.csv",readers)):
        emit(out/name,rows)
        hashes[name] = digest(out/name)
    write_json(out/"audit.json",dict(schema="e002/word-read-checked-v1",source=str(sample.run),
        manifest=sample.manifest_sha256,selection=proof,parent=worker.AUDIT,shards=shards,model="qwen",
        arms=list(ARMS),menus=list(MENUS),rows=len(cases),counts=counts,checker=digest(__file__),
        dependencies={k:digest(worker.EXP/"e002"/(k+".py")) for k in ("inc_label_grid_check","inc_order_check",
                      "inc_counterpart_check","inc_parent","inc_score","scoring")},sha=hashes,
        note="J8 strict single-letter scoring and eight conditional logp values. N code uses paired V only offline.",
        trace="All heads reduced on device. One reader/head per layer recomputed on CPU from recorded QK logits.",
        dose="TV goal on shuffle is unshuffled contrast on that arm's own live activations.",
        cost="Extra FP32 QK and PV MACs include audit computations. Excludes rotations and reductions."))
    print(out,len(cases),counts)


def sample_pair_view(sample,pid):
    q, = [q for q in sample.by_pair[pid] if q["kind"]=="type" and q["role"]=="normal"]
    return q["view_id"]


if __name__=="__main__":
    run(**worker.arguments(check=True))

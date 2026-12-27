"""G34. Isolate two edits to LOW_LINEAR and one edit to the dual U prefix."""
from collections import Counter
from contextlib import ExitStack
from itertools import islice
import json
import os
from pathlib import Path
import sys

import binary_inputs as bi
import gate_replay as g
from gate_replay import old
import paired
from paired import check
import study as st
import switches as sw


PRED = ["R01","G02","G06","R05"]
OUT = ["predictions.jsonl","summary.json","audit.json"]
# Bits: remove L residual cover, fix L schedule, make U use only UP_BASE.
NEW = ("100","011","111")
ARMS = [f"r34_{k}_{mode}" for k in g.PARENTS for mode in NEW]


def cells(k):
    return {"000":g.PARENTS[k],"100":f"r34_{k}_100","010":f"s{k}_schedule",
            "001":f"{k}_ub","110":f"{k}_lf","101":f"s{k}_rc",
            "011":f"r34_{k}_011","111":f"r34_{k}_111"}


def dispatch(branch,action,mode):
    """Return the physical source and normalized action name, solely from the recorded gate."""
    check(mode in cells("p"),"unexpected edit")
    a,b,c = map(int,mode)
    if branch == "U":
        check(action in (old.UP_RANK,old.UP_BASE),"unexpected U action")
        return ("ub",old.UP_BASE) if c else ("original",action)
    if branch == "B":
        check(action == old.SIDE,"unexpected B action")
        return "original",action
    check(branch == "L" and action in (old.LOW_LINEAR,old.LOW_FIXED),"unexpected low action")
    if action == old.LOW_FIXED or (a and b):
        return "lf",old.LOW_FIXED
    if a:
        return "rc","low_linear_plain_cover"
    if b:
        return "schedule","low_fixed_rank_cover"
    return "original",action


def same(x,y,keys):
    check(all(x[k] == y[k] for k in keys),"source disagreement")


def verify_cut(x,prior,op,original,edits):
    same(x,prior,(*sw.INPUT,"signals","maps_sha","branch"))
    base,branch,action = prior["arm"],prior["branch"],prior["action"]
    check(x["base"] == base and x["intervention"] == op,"wrong intervention")
    y = x["readout_arm"]
    origin = original[y.removeprefix("@R01/")] if y.startswith("@R01/") else edits[y]
    check(origin["readout_arm"] == origin["arm"],"unresolved readout")
    same(x,origin,sw.INPUT+g.READOUT)
    check(len(x["order"]) == len(x["selected"]) == 192 and x["selected"] == sorted(set(x["order"]))
          and 0 <= x["selected"][0] <= x["selected"][-1] < 576
          and x["score"] == x["yes"]-x["no"],"readout or budget")
    collapsed = branch == "U" and op == "rc"
    dual = branch == "U" and not collapsed
    check(x["collapsed"] == collapsed and x["dual"] == dual
          and x["local_used"] == (branch=="B") and x["steps"] == 192+178*dual
          and x["action"] == (old.UP_RANK if collapsed else action)
          and x["x"] == (0 if collapsed else prior["x"]),"prefix or dispatch")
    linear = action == old.LOW_LINEAR
    cover = (linear or action == old.UP_RANK) and op == "schedule"
    schedule = "off" if branch == "B" else "linear" if linear and op == "rc" else "fixed"
    check((x["weight"],x["schedule"],x["residual_distance"],x["residual_cover"],x["residual_used"])
          == ({"L":2,"B":4,"U":8}[branch],schedule,branch=="L",cover,branch=="L" or dual),
          "effective settings")
    if collapsed:
        same(x,original[old.UP_BASE],sw.MATCH)
    elif not linear:
        same(x,prior,sw.MATCH)


def derive(rec,original,legacy,binary,edits,counts):
    for name in (*g.PARENTS.values(),*g.ACTIONS):
        sw.verify(original[name],original,rec)
    for k,base in g.PARENTS.items():
        prior = original[base]
        branch,act = prior["branch"],prior["action"]
        same(prior,original[act],sw.MATCH)
        check(prior["steps"] == (370 if branch=="U" else 192),"parent steps")
        sources = dict(original=prior,lf=original[old.LOW_FIXED],ub=original[old.UP_BASE])
        for op in ("rc","schedule"):
            x = edits[f"s{k}_{op}"]
            verify_cut(x,prior,op,original,edits)
            sources[op] = x
        previous = {**legacy,**edits,**original}
        for mode,name in cells(k).items():
            path,action = dispatch(branch,act,mode)
            source = sources[path]
            if mode not in NEW:
                x = previous[name]
                same(x,source,(*g.READOUT,"order","id","k","role","visual_hash"))
                check(x["branch"] == branch,"source branch")
                if name in legacy:
                    check(x["action"] == action and x["x"] == source["x"],"historical G02")
                continue
            r = {f:source[f] for f in bi.SOURCE}
            dual = branch == "U" and mode[-1] == "0"
            check(r["steps"] == 192 + 178*dual,"derived steps")
            r.update(arm=name,action=action,branch=branch,x=prior["x"] if dual else None,
                     source_run="R05" if path in ("rc","schedule") else "R01",
                     source_arm=source["arm"],base=base,mode=mode)
            if mode == "111":
                binary_row = binary[f"b6_{k}_bin"]
                sw.verify(binary_row,original,rec)
                check(binary_row["branch"] == ("L" if branch=="L" else "H") and
                      binary_row["signals"]["PKB0131"] == prior["signals"]["PKB0131"],"binary gate")
                same(binary_row,original[old.UP_BASE] if branch=="B" else source,sw.MATCH)
            counts[rec["dataset"],rec["role"],name,act,action,path] += 1
            yield r


def registry(state):
    cfg=state["config"]
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and cfg["name"]=="G34"
          and cfg["samples"]==["A","calibration"] and cfg["kind"]=="replay"
          and cfg["pred"]==cfg["parents"]==PRED and cfg["arms"]==ARMS and cfg["outputs"]==OUT,
          "configuration")
    paths=[st.manifest(k) for k in cfg["samples"]]
    check(state["samples"]=={p.stem:st.sha(p) for p in paths},"samples")
    ids=paired.manifests(*paths)
    specs={}
    for i,tag in enumerate(PRED):
        st.check_stop()
        root,f,s,files=st.info(tag)
        c=f["config"]
        check(c["name"]==tag and s["receipt"]==state["receipts"][tag] and root.name==state["parents"][i]
              and state["samples"]==f["samples"] and files and all(Path(p).name=="predictions.jsonl" for p in files),
              "prediction lineage")
        if tag in ("R01","R05"):
            check(c["k"]==192 and c["model"]==g.MODEL and c["size"]==672 and c["backend"]=="sdpa"
                  and c["dtype"]=="BF16" and not c["tf32"] and not c["audit"]
                  and c["readout"]=="all; FP32 log_softmax Yes 9454 - No 2753","physical protocol")
            if tag=="R05":
                check(c["extension"]=="surgery" and c["check_arms"] and
                      c["cache_run"]==c["reuse_index"]["source"]==state["parents"][0],"physical source")
            arms=c["arms"]
        else:
            check(c["pred"]==["R01"] and f["parents"]==state["parents"][:1]
                  and f["receipts"]=={"R01":state["receipts"]["R01"]},"historical source")
            arms=st.get(st.path_for(tag,"out/summary.json"))["arms"]
        specs[tag]=files,arms
    return ids,specs


def indexed(streams,arms):
    """R05 uses eight shards, R01 seven. Index immutable image offsets, no positional joins."""
    index={}
    for stream in streams:
        while True:
            start=stream.tell()
            line=stream.readline()
            if not line:
                break
            first=json.loads(line)
            sid=first["id"]
            check(sid not in index and first["arm"]==arms[0],"duplicate R05 or arm order")
            index[sid]=(stream,start)
            check(len(list(islice(stream,len(arms)-1)))==len(arms)-1,"truncated R05")
    return index


def consume(index,sid,arms):
    stream,start=index.pop(sid)
    stream.seek(start)
    group={}
    for arm in arms:
        row=json.loads(stream.readline())
        check(row["id"]==sid and row["arm"]==arm and arm not in group,"R05 block identity")
        group[arm]=row
    return group


def main(path):
    state=st.get(path)
    ids,specs=registry(state)
    counts=Counter()
    with ExitStack() as stack,bi.Replay(path.parent/"out",ARMS) as replay:
        files,arms=specs["R05"]
        index=indexed([stack.enter_context(open(file,"rb")) for file in files],arms)
        check(index.keys()==ids.keys(),"unknown R05 IDs")
        streams=[sw.blocks(*specs[tag]) for tag in PRED[:-1]]
        for i,((sid,src),(u,oldgate),(v,binary)) in enumerate(zip(*streams,strict=True)):
            if i%500==0:
                st.check_stop()
                print(i,flush=True)
            check(sid==u==v,"source alignment")
            edits=consume(index,sid,arms)
            replay.emit(ids[sid],derive(ids[sid],src,oldgate,binary,edits,counts))
        check(not index and replay.seen==ids.keys() and sum(counts.values())==len(ARMS)*len(ids),"incomplete")
    stats=[dict(dataset=d,role=role,arm=a,parent_action=p,action=q,path=t,n=n)
           for (d,role,a,p,q,t),n in sorted(counts.items())]
    replay.finish(state,new_forwards=0,cells={k:cells(k) for k in g.PARENTS},
                  parent_cells=len(ids)*10,binary_checks=len(ids)*2,paths=stats)


if __name__=="__main__":
    main(Path(sys.argv[1]))

"""G35. Keep the first gate and ask what the diffuse arm contributes."""
from collections import Counter
from contextlib import ExitStack
import os
from pathlib import Path
import sys

import binary_inputs as bi
import component_replay as cr
from gate_replay import P61, MODEL, old, READOUT
from paired import check, label
import study as st
import switches as sw


PRED=[*cr.PRED,"G34","R19"]
J="j12_joint"
RAW="plain_4"
MODES=("local","plain","absorb","low")
HIGH={"ub":old.UP_BASE,"j":J}
HIST={("ub","absorb"):"b6_p_bin",("j","absorb"):"m15_p_lf_j",("ub","local"):"r34_p_111"}
SPECS={HIST.get((h,m),f"r35_{h}_{m}"):(h,m) for h in HIGH for m in MODES}
ARMS=[n for n in SPECS if n not in HIST.values()]


def name(high,mode):
    return next(n for n,v in SPECS.items() if v==(high,mode))


def dispatch(branch,high,mode):
    """Original branch computed without any reference to the outcome or target."""
    check(branch in ("L","U","B") and high in HIGH and mode in MODES,"unsupported routing")
    if branch=="L":
        return old.LOW_FIXED
    if branch=="U" or mode=="absorb":
        return HIGH[high]
    return {"low":old.LOW_FIXED,"local":old.SIDE,"plain":RAW}[mode]


def verify_response(row,owner,original):
    key=row["readout_arm"]
    y=original[key[5:]] if key.startswith("@R01/") else owner[key]
    check(y["arm"]==y["readout_arm"],"non-primary readout")
    cr.same(row,y,sw.INPUT+READOUT)
    check(row["score"]==row["yes"]-row["no"] and len(row["order"])==len(row["selected"])==192
          and row["selected"]==sorted(set(row["order"])) and 0<=row["selected"][0]<=row["selected"][-1]<576,
          "incompatible arm")


def validate(record,original,binary,surgery,triple,live):
    parent=original[P61]
    branch=parent["branch"]
    for arm in (P61,old.LOW_FIXED,old.UP_BASE,old.SIDE):
        sw.verify(original[arm],original,record)
    check(branch in ("L","B","U") and
          (branch!="L")== (parent["signals"]["PKB0131"]>=old.RISK_THRESHOLD),"first gate")
    local=surgery["sp_local"]
    cr.same(local,parent,(*sw.INPUT,"branch","action","maps_sha","signals"))
    verify_response(local,surgery,original)
    check(local["base"]==P61 and local["intervention"]=="local" and not local["local_used"],"not local cut")
    if branch=="B":
        check(parent["action"]==old.SIDE and local["weight"]==4 and local["schedule"]=="off"
              and not local["dual"] and not local["residual_used"] and local["steps"]==192,"plain B")
        cr.same(parent,original[old.SIDE],sw.MATCH)
    else:
        cr.same(local,parent,sw.MATCH)
    paths={old.LOW_FIXED:("R01",original[old.LOW_FIXED]),old.UP_BASE:("R01",original[old.UP_BASE]),
           old.SIDE:("R01",original[old.SIDE]),RAW:("R05",local)}
    history={name("ub","absorb"):binary[name("ub","absorb")],name("ub","local"):triple[name("ub","local")],
             name("j","absorb"):live[name("j","absorb")]}
    current=history[name("j","absorb")]
    verify_response(current,live,original)
    if branch!="L":
        paths[J]=("R19",current)
    for arm,row in history.items():
        h,m=SPECS[arm]
        action=dispatch(branch,h,m)
        check(row["action"]==action and row["steps"]==192 and row["x"] is None,"dispatch or steps")
        cr.same(row,parent,sw.INPUT)
        if m=="local":
            check(row["branch"]==branch,"G34 region")
        else:
            check(row["branch"]==("L" if branch=="L" else "H") and row["maps_sha"]==parent["maps_sha"]
                  and row["signals"]=={"PKB0131":parent["signals"]["PKB0131"]},"binary gate")
        cr.same(row,paths[action][1],sw.MATCH)
    return branch,paths


def derive(record,original,binary,surgery,triple,live,counts):
    branch,paths=validate(record,original,binary,surgery,triple,live)
    for arm,(h,m) in SPECS.items():
        action=dispatch(branch,h,m)
        counts[record["dataset"],record["role"],label(record),arm,branch,action]+=1
        if arm in HIST.values():
            continue
        parent,source=paths[action]
        check(source["steps"]==192,"non-simple action")
        r={k:source[k] for k in bi.SOURCE}
        r.update(arm=arm,branch=branch,action=action,high=h,mode=m,x=None,source_run=parent,
                 source_arm=source["arm"],signals={key:val for key,val in original[P61]["signals"].items()
                                                 if key in ("PKB0131","CP31")},maps_sha=original[P61]["maps_sha"])
        cr.same(r,source,sw.MATCH)
        yield r


def registry(state):
    c=state["config"]
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and c["name"]=="G35" and c["kind"]=="replay"
          and c["pred"]==c["parents"]==PRED and c["arms"]==ARMS and c["samples"]==["A","calibration"]
          and c["outputs"]==cr.OUT,"wrong design")
    root,g,accepted,files=st.info("G34")
    ids,specs=cr.registry(g)
    check(g["samples"]==state["samples"] and state["parents"][:-1]==g["parents"]+[root.name]
          and all(state["receipts"][t]==g["receipts"][t] for t in cr.PRED)
          and accepted["receipt"]==state["receipts"]["G34"],"G34 provenance")
    specs["G34"]=files,cr.ARMS
    root,q,accepted,files=st.info("R19")
    src=q["config"]
    check(state["parents"][-1]==root.name and state["receipts"]["R19"]==accepted["receipt"]
          and q["samples"]==state["samples"] and q["cpu"]["G06"]["receipt"]==g["receipts"]["G06"]
          and g["parents"][0] in q["parent_run_ids"],"R19 provenance")
    check(src["extension"]=="live_cuts" and src["k"]==192 and src["size"]==672 and src["model"]==MODEL
          and not src["audit"] and src["check_arms"] and src["backend"]=="sdpa" and src["dtype"]=="BF16"
          and not src["tf32"] and src["readout"]=="all; FP32 log_softmax Yes 9454 - No 2753","R19 protocol")
    specs["R19"]=files,src["arms"]
    return ids,specs


def main(path):
    state=st.get(path)
    ids,specs=registry(state)
    counts=Counter()
    with ExitStack() as stack,bi.Replay(path.parent/"out",ARMS) as replay:
        indices={}
        for tag in ("R05","R19"):
            files,arms=specs[tag]
            indices[tag]=cr.indexed([stack.enter_context(open(file,"rb")) for file in files],arms)
            check(indices[tag].keys()==ids.keys(),"source IDs")
        streams=[sw.blocks(*specs[t]) for t in ("R01","G06","G34")]
        for i,((sid,original),(s,binary),(u,triple)) in enumerate(zip(*streams,strict=True)):
            if i%500==0:
                st.check_stop()
                print(i,flush=True)
            check(sid==s==u,"replay order")
            surgery,live=[cr.consume(indices[t],sid,specs[t][1]) for t in ("R05","R19")]
            replay.emit(ids[sid],derive(ids[sid],original,binary,surgery,triple,live,counts))
        check(not any(indices.values()) and len(ids)==len(replay.seen),"incomplete alignment")
    check(sum(counts.values())==len(SPECS)*len(ids),"missing routing totals")
    cases=[dict(dataset=d,role=r,size=size,arm=a,original_branch=b,action=q,n=n)
           for (d,r,size,a,b,q),n in sorted(counts.items())]
    replay.finish(state,new_forwards=0,checked=len(ids)*len(HIST),sources=cases)


if __name__=="__main__":main(Path(sys.argv[1]))

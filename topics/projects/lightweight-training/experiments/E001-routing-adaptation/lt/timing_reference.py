"""T5. Cold T1 versus resident normal h16+merger tensors in one serial process."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from . import timing as t1, timing_brief as brief
from .locks import ROOT, digest
from .records import matches_run_uri
from .score_io import check
from .timing_stages import prior, read, PARENT, LEDGER

VERSION = "resident-vision-v1"
PREFIX = ("cold_", "resident_")
SHAPE = {"h16": (256, 4, 1280), "z": (256, 3584)}
BYTES = 2*sum(int(np.prod(s)) for s in SHAPE.values())
DRAWS = 2000


def expand(arms):
    return [dict(a, name=prefix+a["name"]) for prefix in PREFIX for a in arms]


def validate(c, original=None):
    """Called on the materialized dispatch config and inside the worker."""
    if original is None:
        original = prior()[0]
    old = Path(original["source_dir"])
    check(digest(old/"sha256.json")==original["source_hash"],"T1 source lock")
    files = read(old/"sha256.json")
    for module in ("timing","timing_panel","host","routes"):
        check(digest(Path(__file__).with_name(module+".py"))==files["lt/"+module+".py"],"T1 drift "+module)
    names = t1.protocol(c)
    changed = {"source_dir", "source_hash", "commit"}
    expect = dict(original, label="T5", parents=original["parents"]+[PARENT],
                  timing_reference=VERSION, timing_arms=expand(original["timing_arms"]))
    check(set(c)==set(expect) and all(c[k]==v for k,v in expect.items() if k not in changed)
          and c["soft_limit"]==1580 and c["timeout_seconds"]==1740 and len(names)==6,
          "T5 protocol drift")
    return names


def supports(warm, measured):
    """Only the first reference of each actually requested view, in order of first use."""
    usage, ids = {}, {}
    for phase,rows in (("warm",warm),("measured",measured)):
        for r in rows:
            sid = r["support_view_ids"][0]
            uri = r["supports"][0]
            source = r["support_sha256s"][0]
            check(uri.endswith("#"+source) and len(source)==64 and r["support_role"]=="bank"
                  and ids.setdefault(sid,(uri,source))==(uri,source),"support identity")
            usage.setdefault(sid,dict(reference=sid,source=source,warm=0,measured=0))[phase] += 1
    check(len(ids)==len(set(ids.values()))==len({s for _,s in ids.values()})==108
          and sum(x["measured"]>0 for x in usage.values())==107,"unexpected working set")
    return [(ids[k][0],v) for k,v in usage.items()]


def signature(data, device):
    check(set(data)=={"hw",*SHAPE} and tuple(data["hw"])==(16,16),"unexpected resident state")
    for name,shape in SHAPE.items():
        t = data[name]
        check(t.shape==shape and t.dtype==torch.bfloat16 and t.device==device
              and not t.requires_grad and t.untyped_storage().nbytes()==t.numel()*t.element_size(),
              "unexpected resident tensor")
    return {k:t1.tensor_hash(data[k]) for k in SHAPE}


def prep_stats(raw, warm, measured):
    expected = supports(warm,measured)
    for x,(_,support) in zip(raw,expected,strict=True):
        check(all(x[k]==s for k,s in support.items()) and x["bytes"]==BYTES and
              x["elapsed_ns"]>0 and 0<x["before"]<=x["peak"]<=x["peak_reserved"]
              and 0<x["after"]<=x["peak"] and set(x["hashes"])==set(SHAPE) and
              all(len(bytes.fromhex(v))==32 for v in x["hashes"].values()),"invalid preparation")
    ms = np.array([x["elapsed_ns"] for x in raw])/1e6
    return dict(supports=len(raw),measured_supports=sum(x["measured"]>0 for x in raw),
                bytes_per_reference=BYTES,logical_bytes=BYTES*len(raw),
                before=raw[0]["before"],after=raw[-1]["after"],
                allocated_delta=raw[-1]["after"]-raw[0]["before"],
                reserved_delta=raw[-1]["reserved_after"]-raw[0]["reserved_before"],
                peak_bytes=max(x["peak"] for x in raw),peak_reserved=max(x["peak_reserved"] for x in raw),
                total_ms=float(ms.sum()),first_ms=float(ms[0]),p50_ms=float(np.median(ms)),
                p95_ms=float(np.percentile(ms,95)),max_ms=float(ms.max()))


def prepare(host, warm, measured, out, index):
    bank,records = {},[]
    check(host.device.type=="cuda","GPU-resident working set required")
    with (out/"reference.jsonl").open("x") as raw, (out/"reference_device.jsonl").open("x") as log:
        for i,(uri,item) in enumerate(supports(warm,measured)):
            if i%16==0:
                t1.dump(log,t1.observation(index,i))
                log.flush()
            sid = item["reference"]
            rgb = t1.load_image(uri)
            check(rgb.mode=="RGB" and rgb.size==(1024,1024),"unexpected normal image")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before,res = torch.cuda.memory_allocated(),torch.cuda.memory_reserved()
            t0 = time.perf_counter_ns()
            bank[sid] = host.visual(rgb.resize((host.side,host.side),Image.Resampling.BICUBIC))
            torch.cuda.synchronize()
            ns = time.perf_counter_ns()-t0
            entry = dict(**item,bytes=BYTES,elapsed_ns=ns,before=before,after=torch.cuda.memory_allocated(),
                         reserved_before=res,reserved_after=torch.cuda.memory_reserved(),
                         peak=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                         hashes=signature(bank[sid],host.device))
            t1.dump(raw,entry)
            raw.flush()
            records.append(entry)
        t1.dump(log,t1.observation(index,len(bank)))
    check(len({x[k].untyped_storage().data_ptr() for x in bank.values() for k in SHAPE})==2*len(bank),
          "aliased reference storage")
    return bank,records


def resident_one(host, query, sid, bank, prompt, cfg, model):
    """T1.run_one with reference resize+vision replaced by a timed per-request lookup."""
    host.text.encode.cache_clear()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    t0 = time.perf_counter_ns()
    q = host.visual(query.resize((host.side,host.side),Image.Resampling.BICUBIC))
    r = bank[sid]
    pair = t1.Routes(q,[r])
    slots = t1.inputs(pair,cfg["route"],cfg["k"],cfg,model)
    packed = host.pack(slots,prompt,model)
    logits = host.logits([packed])[0]
    token = int(logits.argmax().item())
    torch.cuda.synchronize()
    ns = time.perf_counter_ns()-t0
    peak,reserved = torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()
    check(ns>0 and torch.isfinite(logits).all(),"invalid timing/score")
    k = len(slots[-1]["idx"])
    check(len(slots)==2 and len(slots[0]["idx"])==16 and k==cfg["k"],"budget")
    code = host.text.tok.decode([token])
    opts = logits[packed[2]].tolist()
    check(code not in prompt["letters"] or opts[prompt["letters"].index(code)]==max(opts),"greedy conflict")
    return dict(elapsed_ns=ns,baseline_bytes=resident,peak_bytes=peak,peak_reserved=reserved,
                input_length=len(packed[0]),generated=1,first_id=token,pred=code,options=opts,
                kq=k,kr=[16],kextra=0,layout=t1.slot_info(slots),positions=t1.tensor_hash(packed[1]))


def load_lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def quality_replay(warm, measured, names, traces, parent):
    """All warm and measured predictions. Match by ID, replicate and original budget."""
    original = names[:3]
    baseline = [k.removeprefix(PREFIX[0]) for k in original]
    check(names==[p+n for p in PREFIX for n in baseline],"unexpected arm mapping")
    brief.replay(warm,measured,baseline,parent)
    _,times = brief.replay(warm,measured,names,traces)
    skip = {"elapsed_ns","baseline_bytes","peak_bytes","peak_reserved","order","arm"}
    index = {(x["qid"],x["repeat"],x["arm"]):x for x in parent}
    check(len(index)==len(parent)==1776 and len(traces)==3552,"incomplete replay")
    for x in traces:
        ref = index[x["qid"],x["repeat"],x["arm"].split("_",1)[1]]
        check(x.keys()==ref.keys(),"changed measurement fields")
        changed = [k for k in ref if k not in skip and x[k]!=ref[k]]
        check(not changed,f'T1 drift {x["qid"]} {x["arm"]} {changed}')
    return times


def paired(measured, names, times, draws):
    """Each contrast uses the same draws and computes differences of pooled quantiles."""
    comparisons = [(0,1),(0,2),(1,2),(0,3),(1,4),(2,5),(3,4),(3,5),(4,5)]
    out = []
    for i,j in comparisons:
        a,b = names[i],names[j]
        two = {k:v for k,v in times.items() if k[2] in (a,b)}
        stats = t1.paired_latency(measured,[a,b],two,draws=draws)
        out.extend(dict(reference=a,**r) for r in stats["rows"] if r["arm"]==b)
    return out


def summary(warm, measured, names, traces, parent, preparation, draws=DRAWS):
    times = quality_replay(warm,measured,names,traces,parent)
    eligible = [x for x in traces if x["repeat"]>=0]
    report = t1.summaries(measured,names,eligible,draws=draws)
    order = Counter((x["arm"],x["field"],x["repeat"],x["order"]) for x in eligible)
    check(len(order)==6*4*3*6 and set(order.values())=={8},"unbalanced rank")
    ranks = {a:[float(np.median([x["elapsed_ns"] for x in eligible if x["arm"]==a and x["order"]==r]))/1e6
                for r in range(6)] for a in names}
    report.update(version=VERSION,parent=PARENT,evidence=LEDGER,replay_exact=len(traces),
                  resident_cold_pairs=len(parent),paired=paired(measured,names,times,draws),
                  order_p50_ms=ranks,preparation=prep_stats(preparation,warm,measured))
    for key,prep_key in (("peak_bytes","peak"),("peak_reserved","peak_reserved")):
        report[key] = max(max(x[key] for x in traces),max(x[prep_key] for x in preparation))
    return report


def validate_models(meta, baseline, names, sha):
    check(meta==expand(baseline["models"]) and names==[m["name"] for m in meta] and
          sha==baseline["selection"],"weights or selection drift")


@torch.no_grad()
def measure(host,rows,c,out,start):
    original,baseline,path = prior()
    names = validate(c,original)
    warm,measured,sha = t1.timing_panel()
    available = {r["view_id"]:r for r in rows}
    check(len(rows)==len(available)==384 and all(all(available[r["view_id"]][k]==r[k] for k in
          ("image","supports","support_view_ids","questions")) for r in warm+measured),"manifest drift")
    models,meta = t1.arm_models(c,host)
    validate_models(meta,baseline,names,sha)
    check(len({id(model) for _,model in models.values()})==1,"shared adapter")
    index = read(out/"request.json")["gpu"]
    t1.put(out,"timing_inputs.json",dict(models=meta,selection=sha,clock="perf_counter_ns",
           timer=time.get_clock_info("perf_counter").implementation,active_pid=os.getpid(),arms=names,
           visible=os.environ["CUDA_VISIBLE_DEVICES"],timing_reference=VERSION,t1=PARENT))
    bank,prep = prepare(host,warm,measured,out,index)
    count = 0
    with (out/"measurements.jsonl").open("x") as raw,(out/"device.jsonl").open("x") as log:
        for rep in (-1,0,1,2):
            for i,r in enumerate(warm if rep<0 else measured):
                if i%16==0:
                    t1.dump(log,t1.observation(index,count))
                    log.flush()
                    raw.flush()
                    t1.note(processed=count,repeat=rep,elapsed=time.monotonic()-start)
                    if time.monotonic()-start>c["soft_limit"]:
                        return dict(complete=False,processed=count)
                rgb = t1.images(r)
                q,sid = r["questions"][r["field"]],r["support_view_ids"][0]
                for rank,arm in enumerate(t1.arm_order(names,i,max(0,rep))):
                    if arm.startswith(PREFIX[0]):
                        result = t1.run_one(host,rgb,q,*models[arm])
                    else:
                        result = resident_one(host,rgb[0],sid,bank,q,*models[arm])
                    t1.dump(raw,dict(**result,repeat=rep,arm=arm,index=i,order=rank,group_id=r["group_id"],
                                     view=r["view_id"],reference=sid,field=r["field"],
                                     qid=q["question_id"],answer=q["answer"]))
                    count += int(rep>=0)
        t1.dump(log,t1.observation(index,count))
    check(count==3456 and not host.hits and not host.writes,"unexpected timing or disk-cache traffic")
    after = {k:signature(v,host.device) for k,v in bank.items()}
    check(after=={x["reference"]:x["hashes"] for x in prep},"reference mutation")
    t1.put(out,"reference_final.json",after)
    report = summary(warm,measured,names,load_lines(out/"measurements.jsonl"),load_lines(path),prep)
    t1.put(out,"latency.json",report)
    return dict(complete=True,processed=count,warm_samples=len(warm)*len(names),
                total_peak=report["peak_bytes"],
                metrics=[dict(name=v["percentile"]+"_ms",value=v["ms"],task="latency",arm=v["arm"],
                              split="dev1+dev2",source="latency.json") for v in report["rows"]])


def audit(d):
    """Read only the registered T5 evidence and its pinned T1 parent. No GPU discovery."""
    rec = read(brief.REGISTER/(d.name+".json"))
    check(rec["run_id"]==d.name and rec["label"]=="T5" and rec["status"]=="passed"
          and rec["action"]=="timing" and rec["acceptance"]["complete"] and rec["acceptance"]["rc"]==0
          and d.resolve()==(ROOT/"runs"/d.name).resolve() and matches_run_uri(rec, d)
          and digest(d/"evidence.json")==rec["evidence"][0]["sha256"],"unregistered T5")
    ledger = read(d/"evidence.json")
    for f in ("config.json","timing_inputs.json","measurements.jsonl","request.json","device.jsonl",
              "reference_device.jsonl","reference.jsonl","reference_final.json","latency.json","result.json"):
        check(digest(d/f)==ledger[f]["sha256"],"changed "+f)
    cfg,meta,req = [read(d/f) for f in ("config.json","timing_inputs.json","request.json")]
    original,baseline,path = prior()
    names = validate(cfg,original)
    warm,measured,sha = t1.timing_panel()
    validate_models(meta["models"],baseline,names,sha)
    check(cfg["parents"]==rec["parent_run_ids"] and digest(d/"config.json")==rec["config_hash"]
          and cfg["source_hash"]==rec["working_tree_hash"] and meta["timing_reference"]==VERSION
          and meta["arms"]==names and meta["selection"]==sha and meta["t1"]==PARENT
          and meta["clock"]=="perf_counter_ns" and meta["visible"]==rec["hardware"]["uuid"],"run drift")
    src = Path(cfg["source_dir"])
    check(digest(src/"sha256.json")==cfg["source_hash"],"snapshot")
    files = read(src/"sha256.json")
    for name in ("timing_reference","timing","timing_panel","timing_brief","timing_stages",
                 "routes","worker","host","learn","dispatch"):
        f = "lt/"+name+".py"
        check(digest(src/f)==files[f],"source drift "+name)
    device = load_lines(d/"device.jsonl")
    env = brief.telemetry(device,meta,req["gpu"],len(names))
    preparation = load_lines(d/"reference.jsonl")
    observations = load_lines(d/"reference_device.jsonl")
    check([x["progress"] for x in observations]==[*range(0,len(preparation),16),len(preparation)] and
          all(a["wall_ns"]<b["wall_ns"] and a["uuid"]==meta["visible"] and a["index"]==req["gpu"]
              and a["pids"]==[meta["active_pid"]] and "3090" in a["name"]
              for a,b in zip(observations,observations[1:]+device[:1],strict=True)),"support telemetry")
    check(read(d/"reference_final.json")=={x["reference"]:x["hashes"] for x in preparation},
          "support digest drift")
    traces = load_lines(d/"measurements.jsonl")
    report = summary(warm,measured,names,traces,load_lines(path),preparation)
    result = read(d/"result.json")
    check(report==read(d/"latency.json") and result["complete"] and result["processed"]==3456
          and result["warm_samples"]==96 and result["cache_hits"]==result["cache_writes"]==0
          and result["wall_s"]<cfg["timeout_seconds"] and result["total_peak"]==report["peak_bytes"],
          "incorrect latency or accounting")
    return dict(run=d.name,ledger=rec["evidence"][0]["sha256"],device=env,**report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",type=Path,required=True)
    args = parser.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU audit only")
    print(json.dumps(audit(args.audit.resolve()),allow_nan=False,indent=2))


if __name__=="__main__":
    main()

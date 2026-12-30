"""T8. Hot-support, synchronous, one-image-at-a-time timing of native routes.

This is an independent execution. There are no cached query tensors, predictions
or labels in the decision function. Per-image timing excludes serialization and
checksums. Each arm sees a fresh CPU -> GPU copy of the same processor output.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import inc_context, inc_routes, inc_cascade as live, signals
from .cohort import Sample
from .config import EXP, digest, load_pilot, run_dir
from .features import TAPS
from .images import load
from .inc_cascade_outcomes import ROUTES
from .inc_cheapgeo import ORDER, plurality
from .inc_fuse import cutoff, cohort
from .inc_geom_fuse import fit
from .inc_native import identity
from .main_table import candidates, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

PROTOCOL="e18728c5e824fe3852757facbe893c45fdf95883f925503209c6adb4e76407c2"
WIDTH={k:n for k,_,_,n in ROUTES if k!="m28"}
WIDTH["guard"]=28
INPUT={k:a for k,a,_,_ in ROUTES if k!="m28"}
INPUT["guard"]="core12.pool"


def version(folder):
    path=folder/"config/t8-protocol.json"
    assert digest(path)==PROTOCOL
    p=json.loads(path.read_bytes())
    assert p["warm"]==4 and p["repeats"]==3 and set(p["arms"])==set(WIDTH)
    log=(EXP/"INCREMENT.md").read_bytes()[:p["prefix_bytes"]]
    assert sha256(log).hexdigest()==p["increment_sha256"]
    for n,k in (("preregistered","t5"),("t6-sensitivity","t6")):
        assert digest(folder/("config/"+n+".json"))==p[k+"_sha"]
    ids=[]
    for k,h in p["splits"].items():
        f=folder/f"config/expand_{k}.json"
        assert digest(f)==h
        ids.extend(json.loads(f.read_bytes()))
    assert len(set(ids))==len(ids)==360
    return p,ids


def order(view,support,rep,arms):
    assert rep in range(3)
    key=lambda a:sha256(f"T8/42/{view}/{support}/{rep//2}/{a}".encode()).digest()
    return sorted(arms,key=key,reverse=bool(rep%2))


def calibrate(folder,pairs,support):
    original=live.calibrate(folder,pairs,support)
    old,_,_=cohort(folder.parents[1]/"dataset/data",{})
    by=defaultdict(dict)
    for row in csv.DictReader((folder/"inputs.csv").open()):
        k=row["key"]
        if row["support"]==support and k in {*INPUT.values(),"g16"}:
            pid=row["pair_id"]
            assert pid not in by[k] and row["support_view"]==old[pid]["support"][support]
            by[k][pid]=float(row["n"])
    assert set(by)=={*INPUT.values(),"g16"} and all(arms.keys()==old.keys() for arms in by.values())
    result={}
    for product,ref in original.items():
        train=sorted(i for i,d in old.items() if d["product"]!=product)
        assert len(train)==340 and sha256("\n".join(train).encode()).hexdigest()==ref["fit_sha"]
        g=np.array([by["g16"][i] for i in train])
        assert ref["g16_median"]==np.median(g)
        cuts={"fixed28":float(np.median(g)),"guard":float(np.median(g)-.25*g.std())}
        result[product]={"g16":float(cutoff(g,10)),"boundary":cuts}
        for a in sorted(set(INPUT.values())):
            x=np.array([[by[a][i],by["g16"][i]] for i in train])
            scores,t,mean,sd=fit(x,x)
            result[product][a]=dict(t=t["t10"],mean=mean.tolist(),sd=sd.tolist())
        assert result[product][live.ARM]==dict(t=ref["cuts"]["original_t10"],mean=ref["means"],sd=ref["sd"])
    return result


def threshold(choice,rules):
    if choice=="g16":
        # live.query uses strict <, pure geometry asks type iff strictly above cutoff.
        return float(np.nextafter(rules["g16"],np.inf))
    return rules["boundary"].get(choice,-np.inf)


def build(choice,layers,z,ref):
    name=INPUT[choice]
    mode,spec=name.split(".")
    if spec=="full":
        r,ri=ref["z"],torch.arange(576,device=z.device)
    else:
        n={"pool":4,"avg64":8}[spec]
        r,ri=signals.pool_reference(ref["z"],(24,24),n,n)
    x={"z":z,"dev":{TAPS.index(k):data["dev"] for k,data in layers.items()}}
    if mode=="core12":
        vi=inc_context.context_rows(mode,x,None)
    else:
        vi=inc_routes.select(mode,x,None)
    assert len(r)+len(vi)==WIDTH[choice]
    return r,ri,z.index_select(0,vi),vi,None


def answer(host,inputs,q):
    r,ri,v,vi,_=inputs
    lm=host.lm
    ids=lm.ids_for(lm.template(q["body"]),[576,576])
    pos=lm.positions(ids,grid(host.device))
    packed=lm.assemble(ids,pos,[r,v],[ri,vi],prompt=q["body"])
    a=lm.answer(packed,q["max_new_tokens"],candidates=candidates(q))
    names=["Yes","No"] if q["kind"]=="binary" else list(q["options"])
    response=dict(ids=a.ids,text=lm.tok.decode(a.ids,skip_special_tokens=True),scores=dict(zip(names,a.scores.tolist(),strict=True)),
                  length=int(packed.embeds.shape[1]),tie=a.bf16_tie,library=a.library_token,stop=a.stop)
    return response,packed.pos


def serve(host,cpu,ref,rules,choice,questions,warm=False):
    # Only the question body, format, and generation limit are present.
    pixels=tuple(t.to(host.device) for t in cpu)
    gate=-np.inf if warm else threshold(choice,rules)
    z,layers,s=live.query(host,pixels,ref,gate)
    g=s["g16"]["score"]
    if z is None:
        return dict(depth=16,g=g,alarm=False,quadrant=None,binary=None,type=None),None,{}
    inputs=build(choice,layers,z,ref)
    vote=plurality([s[k]["quadrant"] for k in ORDER])
    positions={}
    binary=kind=None
    if choice=="g16" and not warm:
        alarm=g>rules["g16"]
        assert alarm
    else:
        binary,positions["binary"]=answer(host,inputs,questions["binary"])
        score=binary["scores"]["Yes"]-binary["scores"]["No"]
        f=rules[INPUT[choice]]
        alarm=float(((np.array([score,g])-f["mean"])/f["sd"]).sum())>f["t"]
    if alarm or warm:
        kind,positions["type"]=answer(host,inputs,questions["type"])
    return dict(depth=32,g=g,alarm=alarm,quadrant=vote if alarm else None,binary=binary,type=kind),inputs,positions


def clock():
    torch.cuda.synchronize()
    return time.perf_counter_ns()


def requested(sample,view,host):
    qs={}
    for q in sample.questions_of(view):
        if q["kind"] in ("binary","type"):
            assert q["prefix"]==host.lm.prefix and q["kind"] not in qs
            qs[q["kind"]]={k:q[k] for k in ("kind","options","max_new_tokens","body")}
    assert set(qs)=={"binary","type"}
    return qs


def build_ref(host,sample,rid):
    cpu=load(sample.support_image(rid))
    t=clock()
    ref=host.features(*(x.to(host.device) for x in cpu),taps=(16,24))
    ns=clock()-t
    return ref,dict(ns=ns,bytes=sum(x.numel()*x.element_size() for x in ref.values()),
                    hashes={k:tensor_digest(v) for k,v in ref.items()},pixels=tensor_digest(cpu[0]))


@torch.no_grad()
def run(source,pairs,frozen,support):
    from .qwen import QwenHost
    folder=run_dir()
    root=folder.parents[2]
    assert source.resolve()==root/"dataset" and pairs.resolve()==folder/"pairs.json"
    sample=Sample(source)
    p,all_ids=version(root)
    members={z["pair_id"]:z for z in sample.pairs}
    ids=json.loads(pairs.read_bytes())
    assert ids and len(set(ids))==len(ids) and set(ids)<=set(all_ids)
    rules=calibrate(frozen,members,support)
    plan=dict(protocol=PROTOCOL,manifest=sample.manifest_sha256,source=str(source),pairs=digest(pairs),
              model=load_pilot()["revisions"]["qwen"],module=digest(__file__),torch=str(torch.__version__),
              pid=os.getpid(),support=support,frozen=str(frozen),rules=rules,gpu=os.environ["CUDA_VISIBLE_DEVICES"])
    ledger=Ledger("inc-hot",run=folder,extra=dict(protocol=PROTOCOL))
    store=Store(folder/"answers/hot.jsonl")
    assert not store.keys
    with stage(ledger,pairs=len(ids)):
        host=QwenHost()
        assert host.lm.text.config._attn_implementation=="sdpa"
        plan.update(gpu_name=torch.cuda.get_device_name(),dtype="bfloat16",backend="sdpa",batch=1)
        cache={}
        refs={}
        inputs=[]
        for pid in ids:
            pair=members[pid]
            rid=pair["support"][support]
            if rid not in cache:
                cache[rid],refs[rid]=build_ref(host,sample,rid)
            for _,item in sample.sides(pair):
                view=item["view_id"]
                inputs.append((pid,view,pair["product"],rid,item["image"]))
        plan.update(references=refs)
        # One independent pass through every layout with both questions, then unmodified cycles.
        warmups=[]
        for slot in range(p["warm"]+1):
            pid,view,product,rid,path=inputs[slot%len(inputs)]
            cpu=load(sample.data/path)
            questions=requested(sample,view,host)
            for arm in order(view,support,slot%3,p["arms"]):
                response,_,_=serve(host,cpu,cache[rid],rules[product],arm,questions,warm=slot==0)
                warmups.append(dict(view=view,arm=arm,forced=slot==0,depth=response["depth"],
                                    binary=bool(response["binary"]),type=bool(response["type"])))
        clock()
        plan["warmups"]=warmups
        plan["pre_measured_peak_mib"]=torch.cuda.max_memory_allocated()/2**20
        proof=folder/"provenance/hot.json"
        write_json(proof,plan)
        fingerprint=digest(proof)
        ledger.add(supports=len(refs),warm=len(warmups))
        for slot,(pid,view,product,rid,path) in enumerate(inputs):
            cpu=load(sample.data/path)
            px=tensor_digest(cpu[0])
            questions=requested(sample,view,host)
            ref,rule=cache[rid],rules[product]
            sequence=[]
            expected={}
            for rep in range(p["repeats"]):
                for position,arm in enumerate(order(view,support,rep,p["arms"])):
                    start=clock()
                    record,rows,coords=serve(host,cpu,ref,rule,arm,questions)
                    stop=clock()
                    assert stop>start
                    record["row_hashes"]=identity(rows) if rows is not None else []
                    record["positions"]={k:tensor_digest(v) for k,v in coords.items()}
                    assert expected.setdefault(arm,record)==record
                    sequence.append(dict(arm=arm,rep=rep,index=position,start=start,elapsed=stop-start,
                                         response=record))
                    del rows,coords
            store.put((support,view),dict(pid=pid,view=view,rid=rid,fingerprint=fingerprint,pixels=px,seq=sequence))
            ledger.add(queries=1,executions=len(sequence))
            if slot%5==0:
                progress(f"{slot+1}/{len(inputs)} {support} hot-support checks")
        assert len(store.keys)==2*len(ids)
        ledger.notes(sha=digest(store.path),manifest=sample.manifest_sha256,protocol=PROTOCOL)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("source","pairs","frozen"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--support",choices=("R1","R2"),required=True)
    run(**vars(parser.parse_args()))

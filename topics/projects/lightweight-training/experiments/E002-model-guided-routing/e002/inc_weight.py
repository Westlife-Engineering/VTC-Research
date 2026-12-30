"""Prefill diagnostic on physical R1 input: multiply reference attention odds downstream.

The unpadded stock BF16 SDPA pass is retained. The *difference* between two FP32
softmax-weighted sums is applied only after the last reference row. Reference
states, all coordinates, text and subsequent cached decoding stay unchanged by
the hook. This is an instrumented measurement, not a kernel speedup.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import json
import math
import torch
from . import inc_native as native, inc_routes as routes, lm as engine
from .cohort import Sample
from .config import EXP,digest,run_dir
from .images import load
from .main_table import answer_record,grid
from .records import Store
from .runlog import Ledger,stage,tensor_digest,write_json,progress

ODDS={"r1":1., "r4":4., "r9":9., "r36":36., "rd4":.25, "rd36":1./36.}


def correction(q,k,v,ref,scale,odds):
    """[H,T,D] after GQA replication, using the original physical raster order."""
    begin=int(ref[-1])+1
    logits=torch.bmm(q[:,begin:].float(),k.float().transpose(1,2))*scale
    axis=torch.arange(q.shape[1],device=q.device)
    allowed=axis[None,:]<=axis[begin:,None]
    logits.masked_fill_(~allowed[None],-torch.inf)
    orig=logits.softmax(-1)
    logits[:,:,ref]+=math.log(odds)
    edited=logits.softmax(-1)
    m0=orig[:,:,ref].sum(2)
    m1=edited[:,:,ref].sum(2)
    delta=torch.bmm(edited-orig,v.float()).transpose(0,1)
    mass_error=(m1-odds*m0/(1+(odds-1.)*m0)).abs().amax()
    return delta,m0,m1,mass_error


@contextmanager
def reweight(packed,odds):
    table,key=engine.ALL_ATTENTION_FUNCTIONS,engine.ATTENTION_NAME
    saved=table[key]
    assert saved is engine._attention and engine._REQUEST is None
    ref=packed.ref_rows
    cut=int(ref[-1])+1
    assert 0<cut<int(packed.query_rows[0]) and int(packed.query_rows[-1])<packed.pred_row
    layers=[]

    def attention(module,query,key,value,attention_mask=None,dropout=0.,scaling=None,is_causal=None,**kw):
        out,state=saved(module,query,key,value,attention_mask,dropout,scaling,is_causal,**kw)
        assert attention_mask is None and not dropout and is_causal is not False and scaling is not None
        assert query.shape[0]==1 and query.shape[2]==key.shape[2]==packed.pred_row+1
        assert query.dtype==key.dtype==value.dtype==out.dtype==torch.bfloat16
        assert module.layer_idx==len(layers)
        keys=engine.repeat_kv(key,module.num_key_value_groups)
        values=engine.repeat_kv(value,module.num_key_value_groups)
        shift,p0,p1,error=correction(query[0],keys[0],values[0],ref,scaling,odds)
        result=out.clone()
        target=out[0,cut:]
        result[0,cut:]=(target.float()+shift).to(out.dtype)
        gap=(result[0,cut:].float()-target.float()).abs()
        # Slots before cut are never overwritten. Include measured change for every layer.
        layers.append(torch.stack([p0.mean(),p1.mean(),p0[:,-1].mean(),p1[:,-1].mean(),
                                   error,gap.max(),(gap>0).float().mean()]))
        return result,state

    result=dict(coefficient=odds, start=cut, last=packed.pred_row, columns=[
        "before","after","pred_before","pred_after","residual","max_change","changed_fraction"])
    table[key]=attention
    try:
        yield result
        assert len(layers)==28
        a=torch.stack(layers)
        assert a.isfinite().all() and float(a[:,4].max())<2.e-5
        if odds==1.:
            assert not bool(a[:,5:].any())
        else:
            assert ((a[:,1]-a[:,0])*(odds-1)>0).all() and (a[:,5]>0).all()
        result["layers"]=a.tolist()
    finally:
        table[key]=saved


def check(row):
    m=row["selection"]["multiplicity"]
    odds=ODDS[row["arm"].split(".")[-1]]
    assert m["coefficient"]==odds and len(m["layers"])==28 and m["last"]==row["input"]["length"]-1
    assert m["start"]==15+row["input"]["rows_ref"]
    for before,after,p0,p1,error,gap,frac in m["layers"]:
        assert all(0<=v<=1.00001 for v in (before,after,p0,p1)) and 0<=error<2.e-5
        assert (after-before)*(odds-1)>0 and (p1-p0)*(odds-1)>0 and gap>0 and 0<frac<=1


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    root, source=run_dir(),args.source.resolve()
    assert root!=source and source not in root.parents
    ids=json.loads(args.pairs.read_text())
    sample=Sample(source)
    by={p["pair_id"]:p for p in sample.pairs}
    assert 0<len(ids)==len(set(ids)) and set(ids)<=set(by)
    old=native.original(source,set(ids))
    assert old
    arms=args.arms
    modes=list(dict.fromkeys(a.rsplit(".",1)[0] for a in arms))
    assert len(set(arms))==len(arms) and all(a.split(".")[-1] in ODDS and not a.endswith(".r1") for a in arms)
    meta=dict(source=str(source),manifest=sample.manifest_sha256,pairs_sha=digest(args.pairs),
              module=digest(native.__file__),routes=digest(routes.__file__),pilot=digest(EXP/"pilot.json"),
              weight=digest(__file__),arms=arms,kinds=["binary"],support="R1",shift=False)
    write_json(root/"provenance/native.json",meta)
    sig=digest(root/"provenance/native.json")
    ledger=Ledger("inc-weight",run=root,extra=dict(fingerprint=sig))
    path=root/"answers/native.jsonl"
    store=Store(path)
    expected={(a,"base",q["question_id"]) for q in sample.questions if q["pair_id"] in ids and q["kind"]=="binary" for a in arms}
    for row in store.all():
        assert row["fingerprint"]==sig and tuple(row["key"]) in expected
        check(row)
    with stage(ledger,pairs=len(ids),previous=len(store.keys)):
        host=QwenHost()
        lm=host.lm
        for j,pid in enumerate(ids):
            pair=by[pid]
            refid=pair["support"]["R1"]
            ref=host.features(*load(sample.support_image(refid),host.device))
            ledger.add(ref_vision=1)
            for side,item in sample.sides(pair):
                q,=[z for z in sample.questions_of(item["view_id"]) if z["kind"]=="binary"]
                full=lm.ids_for(lm.template(q["body"]),[576,576])
                pos=lm.positions(full,grid(host.device))
                query,fp=native.load_query(host,sample,item,"R1",ref,refid,ledger,None)
                seed=item["resized_sha256"]
                if j==0 and side=="normal":
                    z=routes.route("q16.pool",query,ref["z"],seed)
                    original=native.assemble(host,q,full,pos,z)
                    with reweight(original,1.) as witness:
                        replay=answer_record(lm,original,q,z[-1],"base","R1")
                    assert native.same(replay,old[q["question_id"]])
                    write_json(root/"acceptance/replay.json",dict(passed=True,witness=witness,record=replay))
                    ledger.add(witness=1)
                prepared={}
                for mode in modes:
                    inputs=routes.route(mode,query,ref["z"],seed)
                    packed=native.assemble(host,q,full,pos,inputs)
                    trace=dict(inputs[-1],row_hashes=native.identity(inputs),support="R1",support_view_id=refid,
                               source=str(fp),source_hash=digest(fp),pos_sha256=tensor_digest(packed.pos),
                               template_sha256=tensor_digest(full))
                    prepared[mode]=(packed,trace)
                for arm in arms:
                    key=(arm,"base",q["question_id"])
                    if store.has(*key):
                        continue
                    mode,kind=arm.rsplit(".",1)
                    packed,trace=prepared[mode]
                    with reweight(packed,ODDS[kind]) as m:
                        row=answer_record(lm,packed,q,dict(trace),"base","R1")
                    row["selection"]["multiplicity"]=m
                    row.update(arm=arm,fingerprint=sig,test="inc-weight")
                    check(row)
                    store.put(key,row)
                    ledger.add(generations=1,generated_tokens=row["answer"]["steps"])
            progress(f"{j+1}/{len(ids)} {pid} {len(store.keys)}/{len(expected)}",run=root)
        assert store.keys==expected
        ledger.notes(expected=len(expected),answers_sha=digest(path))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--pairs",required=True,type=Path)
    p.add_argument("--arms",required=True,nargs="+")
    run(p.parse_args())

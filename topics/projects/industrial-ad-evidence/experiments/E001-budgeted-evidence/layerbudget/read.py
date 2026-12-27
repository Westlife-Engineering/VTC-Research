"""PC01. Compare stored visual rows by layer, all read against original question positions."""
import json
import sys
import time
from collections import Counter

import torch
from PIL import Image
from attentionqa.mass import representation
from common import OUT,expired,save,parent_file,read_jsonl
from contrast.language import Sharded
from engine import Engine,tensor_hash
from kvreduce.core import answer,compact,discrepancy
from layerbudget.columns import BANDS,GRIDS,METHODS,RECIPES,account,routed,schedule,select
from multitask.panel import panel,rgb
from multitask.precision import recover
from multitask.vqa import template,Answer
from prefixreuse.kvcore import prefill,fingerprint
from scorecard import parents,read


def evaluate(e,rd,p,ts,cap,audit,methods=METHODS):
    pre, = {t["prefix"] for t in ts}
    assert all(t["n"]==p["n"]==196 for t in ts)
    for t in ts:
        assert torch.equal(t["ids"][:,:pre+196],ts[0]["ids"][:,:pre+196])
        assert torch.equal(t["pos"][:,:,:pre+196],ts[0]["pos"][:,:,:pre+196])
        assert torch.equal(t["before"],ts[0]["before"])
    full,mean = [prefill(e,ts[0],*representation(p["visual"],a)) for a in ("full","mean")]
    depth = len(full)
    assert len(mean)==depth==len(e.lm.layers)
    before = fingerprint(full)
    folded = compact(full,pre,False)
    responses,stats,checks = {},{},{}
    caches = dict(full=full,mean=mean,fold=folded,mass=folded)
    for k in methods:
        expired()
        widths = schedule(depth,k)
        if k in caches:
            state = caches[k]
            z = answer(rd,ts,state,k=="mass",cap)
        else:
            state = select(full,pre,widths)
            z = routed(rd,ts,state,pre,widths,cap)
        responses[k] = z
        stats[k] = account(state,pre,widths)
        if audit and k not in ("mean","fold","mass"):
            # A fully stored immutable cache with forbidden visual slots masked instead of removed.
            ref = routed(rd,ts,full,pre,widths,cap,padded=True)
            check = discrepancy(z,ref)
            checks["padded."+k] = check
            assert check["max_error"]<.5,(k,check)
    assert fingerprint(full)==before
    for r in stats.values():
        assert r["bytes_visual"]*(196*depth)==r["row_layers"]*stats["full"]["bytes_visual"]
    return dict(answers=responses,details=stats,checks=checks,origin=before)


@torch.inference_mode()
def main():
    model,part,recipe = sys.argv[1:]
    methods = RECIPES[recipe]
    ids = parents()
    assert model in ("3B","7B") and part in ("pilot","rest")
    loc = 2 if model=="7B" else 1
    raw = ids[loc]
    h = read(raw)
    assert h["panel"]==ids[0] and h["model"]==model and h["part"]==part
    rows = panel(ids[0],part,h["sources"])
    ref = read_jsonl(parent_file(raw,"answers.jsonl"))
    old = {}
    if part=="pilot":
        nr = ids[loc+1]
        assert read(nr)["raw"]==raw
        old = {z["id"]:z for z in read_jsonl(parent_file(nr,"answers.jsonl"))}
        assert len(old)==len(rows)
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    assert h["tokens"]==rd.ids
    start = time.monotonic()
    with (OUT/"answers.jsonl").open("x") as f:
        for i,(r,d) in enumerate(zip(rows,ref,strict=True)):
            expired()
            im = rgb(r).resize((392,392),Image.Resampling.BICUBIC)
            p = e.prepare(im,392,taps=(16,))
            repair = recover(e,p)
            assert r["id"]==d["id"] and r["sha256"]==d["image"]
            assert tensor_hash(p["visual"])==d["visual"]
            ts = [template(e,p,im,q["prompt"],not i) for q in r["questions"]]
            assert [t["template"] for t in ts]==d["template"]
            assert [q["id"] for q in r["questions"]]==d["questions"]
            y = evaluate(e,rd,p,ts,h["cap"],i<2,methods)
            for k in ("full","mean"):
                z = discrepancy(y["answers"][k],d["arms"][k]["answers"])
                assert z["max_error"]<.5,z
                y["checks"]["mf."+k] = z
            if old:
                o = old[r["id"]]
                assert o["questions"]==d["questions"] and o["details"]["full"]["prefix_hash"]==y["origin"]
                for k,name in (("full","full"),("mean","mean"),("fold","full.mean"),("mass","full.weight")):
                    test = discrepancy(y["answers"][k],o["answers"][name])
                    assert test["max_error"]<.25,test
                    y["checks"]["nr."+k] = test
            print(json.dumps(dict(id=d["id"],questions=d["questions"],repair=repair,**y),
                             allow_nan=False,separators=(",",":")),file=f,flush=True)
            if not i or i%4==3:
                print(i+1,len(rows),round(time.monotonic()-start,2),flush=True)
    save("summary.json",dict(inputs=ids,panel=ids[0],part=part,raw=raw,sources=h["sources"],model=model,
         tokens=rd.ids,n=len(rows),methods=methods,recipe=recipe,cap=h["cap"],depth=len(e.lm.layers),
         peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()

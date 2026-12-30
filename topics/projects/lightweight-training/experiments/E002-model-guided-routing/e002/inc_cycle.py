"""O4. Layerwise order controls on X binary questions, one normal support per shard."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from . import inc_cascade, inc_gain, inc_hot, inc_native
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_cycle_hook import ORDERS, physical_reverse, read_order
from .inc_relay import selected
from .inc_source_swap import read, require
from .lm import LM
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

ARMS = tuple(ORDERS)
FILES = ["pilot.json"] + ["e002/"+m+".py" for m in (
    "inc_cycle", "inc_cycle_hook", "inc_gain", "inc_cascade", "inc_cascade_outcomes",
    "inc_hot", "inc_direct", "inc_search", "inc_context", "inc_rank", "inc_routes",
    "features", "signals", "inc_source_swap", "inc_native", "inc_ablate", "inc_relay",
    "qwen", "cohort", "images", "main_table", "config", "lm", "records", "runlog")]


class StockLM(LM):
    """Use the exact LM.answer loop while keeping the Transformers SDPA implementation active."""

    def _instrumented(self, tap=None, block=None, check=False):
        require(tap is block is None and not check and self.text.config._attn_implementation=="sdpa",
                "O4 requires uninstrumented SDPA")
        return nullcontext(SimpleNamespace(gaps={},mass={}))


def metadata(sample,pairs,support):
    return dict(schema="e002/cycle-v1",source=str(sample.run),manifest=sample.manifest_sha256,
                pairs_sha=digest(pairs),model="qwen",support=support,arms=list(ARMS),
                parent_sha=inc_gain.PARENTS["qwen"][1],files={f:digest(EXP/f) for f in FILES})


def pack_input(host,q,support,rid,ref,qry):
    layers = {}
    for k in (16,24):
        layers[k],geometry = inc_cascade.measure(qry[f"h{k}"],ref[f"h{k}"],k)
        if k==16:
            g16 = geometry["g16"]["score"]
    r,ri,v,vi,_ = inc_hot.build("all28",layers,qry["z"],ref)
    inp = r,ri,v,vi,dict(ref_anchors=ri.tolist(),query_cells=vi.tolist())
    info = dict(support=support,support_view_id=rid,g16=g16,row_hashes=inc_native.identity(inp))
    lm = host.lm
    ids = lm.ids_for(lm.template(q["body"]),[576,576])
    return packed_input(host,q,ids,lm.positions(ids,grid(host.device)),inp,info)


def endpoint(parent,q,pack,sel):
    """The archived F row pins both sets of visual bytes, the full template, and retained positions."""
    fields = ("support","support_view_id","ref_anchors","query_cells","template_sha256","pos_sha256","row_hashes")
    require(all(parent["selection"][k]==sel[k] for k in fields)
            and parent["body_sha256"]==hashlib.sha256(q["body"].encode()).hexdigest()
            and parent["question_id"]==q["question_id"] and parent["pair_id"]==q["pair_id"]
            and parent["input"]==dict(rows_ref=16,rows_query=12,length=pack.embeds.size(1),
                                      text_tokens=pack.embeds.size(1)-28,stem_tokens=len(pack.stem_rows),
                                      option_tokens=len(pack.option_rows),query_index=pack.index[1].tolist()),
            "changed F endpoint")


def generate(lm,pack,q,sel,arm,variant,ledger,replay=False,physical=False):
    with read_order(lm,pack,arm,physical) as trace:
        rec = answer_record(lm,pack,q,sel,variant,sel["support"])
    steps = rec["answer"]["steps"]
    require(rec["answer"]["decode_ok"] and len(trace["steps"])==steps, "decode trace")
    ledger.add(generations=1,replays=int(replay or physical),generated_tokens=steps)
    rec["trace"] = trace
    return rec


def compare_reverse(rec,other):
    """A physical reversal has a different packed index and prefill position signature."""
    changed = dict(rec["input"],query_index=rec["input"]["query_index"][::-1])
    require(other["input"]==changed and all(other[k]==rec[k] for k in ("answer","scores","margin")),
            "physical R answer mismatch")
    steps = rec["trace"]["steps"]
    expected = [dict(steps[0],position_sha256=other["pos_sha256"]),*steps[1:]]
    require(other["trace"]["steps"]==expected, "physical R cache mismatch")


def answer(lm,pack,q,sel,arm,variant,old,first,ledger):
    parent,locator = old
    replay = first and arm=="F"
    reuse = arm=="F" and not first
    physical = None
    if reuse:
        rec = {k:v for k,v in parent.items() if k not in ("key","status","diagnostic")}
        rec.update(selection=sel,trace=None,seconds=0.)
        ledger.add(reused=1)
    else:
        rec = generate(lm,pack,q,sel,arm,variant,ledger,replay)
        if replay:
            require(inc_native.same(rec,parent) and json.loads(json.dumps(rec["answer"]))==parent["answer"]
                    and rec["margin"]==parent["margin"], "F replay changed")
        if arm=="R" and first:
            rev = physical_reverse(pack)
            other = generate(lm,rev,q,sel,arm,variant,ledger,physical=True)
            physical = {k:other[k] for k in ("input","answer","scores","margin","seconds","trace")}
            physical.update(embeds_sha256=tensor_digest(rev.embeds),pos_sha256=tensor_digest(rev.pos))
            compare_reverse(rec,physical)
    rec.update(arm=arm,variant=variant,test="inc-cycle",model="qwen",parent=locator,replay=replay,
               reused_from=parent["key"] if reuse else None,physical=physical)
    return rec


@torch.no_grad()
def run(source,pairs,support):
    from .qwen import QwenHost

    out,src = run_dir(),source.resolve(strict=True)
    require(src==out.parents[2]/"dataset" and out.parents[1]==src.parent/"work"
            and pairs.resolve()==out/"pairs.json" and support in ("R1","R2"), "private X shard")
    sample = Sample(src)
    batch = selected(sample,pairs)
    variant = "base" if support=="R1" else "r2"
    qids = {item["view_id"]+"::binary" for pair in batch for _,item in sample.sides(pair)}
    require(sample.manifest_sha256==inc_cascade.X_MANIFEST and len(qids)==2*len(batch)
            and qids<=sample.by_question.keys(), "X binary cohort")
    old = inc_gain.parents(sample,support,"qwen",qids)
    meta = metadata(sample,pairs,support)
    path = out/"provenance/cycle.json"
    if not path.exists():
        write_json(path,meta)
    require(read(path)==meta, "changed shard provenance")
    fp = digest(path)
    expected = {(arm,variant,qid) for arm in ARMS for qid in qids}
    store = Store(out/"answers/cycle.jsonl")
    previous = {}
    for row in store.all():
        key = tuple(row["key"])
        require(row["status"]=="passed" and row["fingerprint"]==fp and key in expected
                and row["parent"]==old["all28",key[2]][1] and row["answer"]["decode_ok"], "stale answer")
        previous[key] = row
    ledger = Ledger("inc-cycle",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(previous)):
        host = QwenHost()
        lm = StockLM(host.lm.model,host.lm.tok,host.lm.prefix)
        for i,pair in enumerate(batch):
            rid = pair["support"][support]
            ref = host.features(*load(sample.support_image(rid),host.device),taps=(16,24))
            ledger.add(ref_vision=1)
            for _,item in sample.sides(pair):
                qid = item["view_id"]+"::binary"
                q = sample.by_question[qid]
                require(q["prefix"]==lm.prefix and q["kind"]=="binary" and q["pair_id"]==pair["pair_id"], "prompt")
                qry = host.features(*load(sample.data/item["image"],host.device),taps=(16,24))
                ledger.add(query_vision=1)
                pack,sel = pack_input(host,q,support,rid,ref,qry)
                parent = old["all28",qid]
                endpoint(parent[0],q,pack,sel)
                for arm in ARMS:
                    key = arm,variant,qid
                    if key in previous:
                        require(previous[key]["selection"]==sel, "changed resumed input")
                        continue
                    rec = answer(lm,pack,q,sel,arm,variant,parent,i==0,ledger)
                    require(rec["input"]==parent[0]["input"], "raster input changed")
                    store.put(key,dict(rec,fingerprint=fp))
                    ledger.add(records=1)
            progress(f"cycle {support} {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=out)
        require(store.keys==expected, "incomplete O4 shard")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    run(**vars(p.parse_args()))

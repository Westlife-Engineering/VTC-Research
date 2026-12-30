"""Numerical replay only: regenerate every M6 ablation directly on the same CUDA stack.

No decoding. Bind each proof to the exact saved tensors and to the original trace.
This distinguishes reduction/rounding differences from execution drift.
"""
import argparse
from pathlib import Path

import torch

from . import inc_amplify as m
from .cohort import Sample, read_lines, view_key
from .config import EXP, digest, run_dir
from .images import load
from .runlog import Ledger, stage, tensor_digest, write_json


def describe(root, wave, support, ids):
    assert wave.isalnum() and root==root.resolve()
    queue = root/"config"/(wave+".queue.json")
    snap = root/"provenance"/wave/"source.json"
    assert m.read(queue)["source_hash"]==digest(snap)
    config = m.read(snap)["files"]
    source = {k:digest(EXP/k) for k in m.FILES}
    assert all(config[n]==v for n,v in source.items())
    jobs = [(j,m.arguments(j["cmd"][1:])) for j in m.read(queue)["jobs"] if j["cmd"][0]=="e002.inc_amplify"]
    wanted = {}
    for j,a in jobs:
        if a.support!=support:
            continue
        assert digest(a.pairs)==j["pairs_sha256"]
        for i in m.read(a.pairs):
            if i in ids:
                assert i not in wanted
                wanted[i] = (j,a)
    assert set(wanted)==set(ids)
    return wanted,dict(wave=wave,queue=digest(queue),support=support,files=source,
                       implementation=digest(__file__),ids=ids)


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    target=run_dir()
    root=target.parents[2]
    assert args.pairs==target/"pairs.json"
    ids=m.read(args.pairs)
    want, meta=describe(root,args.wave,args.support,ids)
    sample=Sample(args.source)
    lookup={p["pair_id"]:p for p in sample.pairs}
    config=target/"provenance/replay.json"
    assert not config.exists()
    write_json(config,meta)
    ledger=Ledger("inc-amp-replay",run=target,extra=dict(fingerprint=digest(config)))
    with stage(ledger,pairs=len(ids)):
        host=QwenHost()
        emitted,shards={},{}
        for i in ids:
            j,a=want[i]
            folder=Path(j["run"])
            if j["name"] not in shards:
                _,spec=m.setup(a,sample,folder)
                assert spec==m.read(folder/"provenance/amplify.json")
                lines=read_lines(folder/"answers/amplify.jsonl")
                wanted={view["view_id"]+"::binary" for p in ids if want[p][0]==j
                        for _,view in sample.sides(lookup[p])}
                prior=m.endpoints(spec,wanted)
                shard={r["question_id"]:r for r in lines if r["arm"]=="target" and r["kind"]=="binary"}
                shards[j["name"]]=prior,shard
            prior,shard=shards[j["name"]]
            pair=lookup[i]
            ref=host.features(*load(sample.support_image(pair["support"][args.support]),host.device),taps=(24,))
            ledger.add(ref_vision=1)
            for _,item in sample.sides(pair):
                view=item["view_id"]
                qid=view+"::binary"
                row=shard[qid]
                old=row["trace"]
                _,_,trace,evidence=m.prepare_view(host,sample,item,ref,prior[qid][0],ledger)
                assert dict(trace,sha256=old["sha256"])==old
                file=folder/"evidence"/(view_key(view)+".pt")
                assert old["sha256"]==digest(file)
                saved=torch.load(file,map_location="cpu",weights_only=True)
                assert saved.keys()==evidence.keys() and view not in emitted
                assert all(torch.equal(t,saved[k]) for k,t in evidence.items())
                emitted[view]=dict(sha=digest(file),tensors={k:tensor_digest(t) for k,t in evidence.items()})
                ledger.add(checked=1)
        assert len(emitted)==2*len(ids)
        dst=target/"evidence/inputs.json"
        write_json(dst,emitted)
        ledger.notes(tensors=digest(dst))


def verified(root, replay, wave, support):
    """Load and validate signed GPU witnesses for the CPU-side acceptance pass."""
    assert replay.isalnum()
    queue=root/"config"/(replay+".queue.json")
    joblist=m.read(queue)
    snapshot=root/"provenance"/replay/"source.json"
    assert joblist["source_hash"]==digest(snapshot)
    assert m.read(snapshot)["files"]["e002/inc_amp_replay.py"]==digest(__file__)
    all_rows={}
    stamps={}
    for j in joblist["jobs"]:
        path=Path(j["run"])
        assert path==root/"work"/replay/j["name"]
        assert j["cmd"][0]=="e002.inc_amp_replay" and j["cmd"][-4:]==["--wave",wave,"--support",support]
        record=m.read(path/"logs/latest.json")
        assert record["passed"] and record["argv"][-len(j["cmd"]):]==j["cmd"]
        assert digest(path/"pairs.json")==j["pairs_sha256"]
        ids=m.read(path/"pairs.json")
        _,meta=describe(root,wave,support,ids)
        p=path/"provenance/replay.json"
        assert meta==m.read(p)
        last=read_lines(path/"logs/timing.jsonl")[-1]
        assert last["status"]=="passed" and last["event"]=="end" and last["fingerprint"]==digest(p)
        file=path/"evidence/inputs.json"
        assert digest(file)==last["notes"]["tensors"]
        stamps[str(file)]=digest(file)
        rows=m.read(file)
        assert not all_rows.keys()&rows.keys() and len(rows)==2*len(ids)
        all_rows.update(rows)
    return all_rows,dict(queue=digest(queue),files=stamps)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("source","pairs"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--wave",required=True)
    ap.add_argument("--support",choices=m.VARIANT,required=True)
    run(ap.parse_args())

"""H3 worker. Qwen SS on X R1 with J8's two common menus. One private shard."""
import argparse
import json
from pathlib import Path

import torch

from . import inc_label_grid as j8
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_camera_inputs import SOURCE, token
from .inc_label_inputs import MENUS, body_hash, inputs, read, require
from .inc_native import identity, same
from .inc_relay import selected
from .inc_word_attention import ARMS, GAINS, LAYERS, intervene, readers
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

AUDIT = "6fb381c8ae0b83acb83f845e9d629a9b03f93a0a989faf080c014fb62cf34302"
FILES = j8.FILES + ["e002/"+name+".py" for name in ("inc_word_read","inc_word_attention","inc_focus")]


def arguments(check=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    if check:
        parser.add_argument("--runs", type=Path, nargs="+", required=True)
        parser.add_argument("--out", type=Path, required=True)
    else:
        parser.add_argument("--pairs", type=Path, required=True)
    return vars(parser.parse_args())


def metadata(sample, split, proof):
    return dict(schema="e002/word-read-v1",source=str(sample.run),manifest=sample.manifest_sha256,
                pairs_sha=digest(split),model="qwen",route="SS",arms=list(ARMS),menus=list(MENUS),
                kind="type",support="R1",depth=32,selection=proof,layers=list(LAYERS),shuffle_gains=list(GAINS),
                parent=AUDIT,files={n:digest(EXP/n) for n in FILES})


def originals(sample, qs, proof):
    """Only audited J8 SS records. Index by full menu and original question ID."""
    folder = sample.run.parent/"summary/label-grid"
    path = folder/"audit.json"
    require(digest(path)==AUDIT and sample.manifest_sha256==SOURCE, "changed J8 endpoint or X cohort")
    audit = read(path)
    require(audit["source"]==str(sample.run) and audit["manifest"]==SOURCE and audit["selection"]==proof
            and digest(folder/"cases.csv")==audit["sha"]["cases.csv"], "J8 source or selector")
    old = {}
    for filename,shard in audit["shards"].items():
        if shard["model"]!="qwen":
            continue
        file = Path(filename)
        meta = file.parents[1]/"provenance/label-grid.json"
        require(file.resolve()==file and file.parents[2]==sample.run.parent/"work/labels01"
                and digest(file)==shard["sha256"] and digest(meta)==shard["meta"]
                and read(meta)["files"]=={n:digest(EXP/n) for n in j8.FILES}, "J8 source or shard changed")
        with file.open() as stream:
            for line,raw in enumerate(stream,1):
                row = json.loads(raw)
                if row["arm"]!="SS":
                    continue
                m,qid = key = row["variant"],row["question_id"]
                q = qs[qid][m]
                require(key not in old and row["key"]==["SS",m,qid] and row["model"]=="qwen"
                        and row["test"]=="inc-label-grid" and row["fingerprint"]==shard["meta"]
                        and row["status"]=="passed" and row["support"]=="R1" and row["answer"]["decode_ok"]
                        and row["body_sha256"]==body_hash(q) and row["asked_id"]==q.get("asked_id",qid)
                        and all(row[k]==q[k] for k in ("pair_id","view_id","role","kind","product","camera",
                                "truth_letter","truth_semantic","area_bin","defect_code","small_batch")),
                        "J8 SS identity")
                old[key] = row, dict(path=filename,line=line,key=row["key"],fingerprint=shard["meta"],
                                     sha256=shard["sha256"])
    require(len(old)==1440 and old.keys()=={(m,qid) for m in MENUS for qid in qs}, "missing J8 SS endpoint")
    return old


def extra_macs(length):
    # QK on the full prompt and twice on 24 keys. Full PV diagnostic plus 24-key correction.
    return len(LAYERS)*28*8*128*(2*length+3*24)


def record(lm,pack,plan,q,key,sel,prev,link,first,ledger):
    arm,m,qid = key
    replay = arm=="SS" and first
    if arm=="SS" and not replay:
        rec = {k:v for k,v in prev.items() if k not in ("key","status","fingerprint","reused_from")}
        rec.update(seconds=0.,reused_from=prev["key"])
        trace,macs = [],0
        ledger.add(reused=1)
    else:
        with intervene(lm,pack,plan,arm) as trace:
            rec = answer_record(lm,pack,q,sel,m,"R1")
        require(rec["answer"]["decode_ok"] and rec["input"]==prev["input"]
                and lm.text.config._attn_implementation=="sdpa", "input, decode or restoration")
        if replay:
            require(same(rec,prev) and rec["margin"]==prev["margin"]
                    and json.loads(json.dumps(rec["answer"]))==prev["answer"]
                    and all(z["gap"]==z["moved"]==0 for z in trace), "nonidentical SS replay")
        macs = extra_macs(rec["input"]["length"])
        ledger.add(generations=1,replays=int(replay),generated_tokens=rec["answer"]["steps"],extra_macs=macs)
    rec.update(test="inc-word-read",model="qwen",arm=arm,parent=link,replay=replay,readers=plan,
               selection=sel,trace=trace,extra_macs=macs)
    return rec


@torch.no_grad()
def run(source,pairs):
    from .qwen import QwenHost
    root,src = run_dir(),source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and pairs.resolve()==root/"pairs.json", "private shard required")
    sample = Sample(src)
    batch = selected(sample,pairs)
    donors,qs,coords,proof = inputs(sample)
    old = originals(sample,qs,proof)
    meta = metadata(sample,pairs,proof)
    path = root/"provenance/word-read.json"
    if not path.exists():
        write_json(path,meta)
    require(meta==read(path), "resume provenance")
    fp = digest(path)
    store = Store(root/"answers/word-read.jsonl")
    expected = [(arm,m,item["view_id"]+"::type") for p in batch for _,item in sample.sides(p)
                for m in MENUS for arm in ARMS]
    for i,r in enumerate(store.all()):
        require(r["status"]=="passed" and r["fingerprint"]==fp and tuple(r["key"])==expected[i],
                "stale record or order")
    ledger = Ledger("inc-word-read",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(store.keys)):
        host = QwenHost()
        lm = host.lm
        require(lm.n_layers==28 and not torch.backends.cuda.matmul.allow_tf32, "need Qwen and FP32")
        for i,p in enumerate(batch):
            rid = p["support"]["R1"]
            ref = load(sample.support_image(rid),host.device)
            ref_z = host.features(*ref,taps=())["z"]
            ledger.add(ref_vision=1)
            for _,item in sample.sides(p):
                view = item["view_id"]
                qid = view+"::type"
                px = load(sample.data/item["image"],host.device)
                data = coords[view+"::binary"]
                a = data["choices"]["a"]
                qry_z = host.features(*px,taps=())["z"]
                ledger.add(query_vision=1)
                require(a["donor"]==rid and data["query_pixels"]==tensor_digest(px[0])
                        and data["query_z"]==tensor_digest(qry_z), "J7 input mismatch")
                inp = j8.routes(ref_z,qry_z,a["cells"])["SS"]
                info = dict(support_view_id=rid,support="R1",ref_pixels=tensor_digest(ref[0]),
                            query_pixels=data["query_pixels"],comparison="absent",selector_sha=token(data),
                            menu_pair_id=donors[p["pair_id"]],row_hashes=identity(inp))
                for m,q in qs[qid].items():
                    prev,link = old[m,qid]
                    ids = lm.ids_for(lm.template(q["body"]),[576,576])
                    pos = lm.positions(ids,grid(host.device))
                    pack,sel = packed_input(host,q,ids,pos,inp,info)
                    require(sel==prev["selection"], "packed input changed since J8")
                    plan = readers(lm.tok,ids,pack.option_rows,q["menu"],q["options"])
                    for arm in ARMS:
                        key = arm,m,qid
                        if store.has(*key):
                            continue
                        r = record(lm,pack,plan,q,key,sel,prev,link,i==0,ledger)
                        store.put(key,dict(r,fingerprint=fp))
                        ledger.add(records=1)
            progress(f"{i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==set(expected), "incomplete shard")
        ledger.notes(answers_sha=digest(store.path),expected=len(expected),parent=AUDIT)


if __name__=="__main__":
    run(**arguments())

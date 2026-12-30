"""O6. Give only the query-to-normal edges the other template's three-axis gap.

Keep every actual row and position in the prompt. A counterfactual read is
formed within each running model, without inserting any foreign activation.
Natural outputs and prefix fingerprints are bound to the accepted O5 wave.
"""
import argparse
import json
from pathlib import Path

import torch

from . import inc_history as h
from .config import EXP, run_dir, digest
from .inc_fuse import require
from .records import Store
from .runlog import Ledger, progress, stage, write_json

ARMS = ("a","i","m","t")
GAPS = {"ad":[102,26],"qwen":[26,102]}
FILES = sorted(set(h.FILES+["e002/inc_spacing.py","e002/inc_spacing_op.py"]))


def accepted(root, proof=None):
    path = root/"summary/history/audit.json"
    info = json.loads(path.read_bytes())
    require(info["root"] == str(root) and info["manifest"] == h.X_MANIFEST and info["n"] == 360
            and info["stage"] in ("history01","history01b") and info["counts"]["tests"] == 23040
            and info["counts"]["captures"] == 11520, "O5 incomplete")
    cases = path.with_name("cases.csv")
    require(digest(cases) == info["sha"][cases.name], "O5 audit mismatch")
    if proof is not None:
        proof[str(cases)] = info["sha"][cases.name]
        proof[str(path)] = digest(path)
    return info


def header(source, pairs, model, support, files=None):
    return dict(schema="O6-v1", source=str(source), pairs=digest(pairs), model=model, support=support,
                manifest=h.X_MANIFEST, history=digest(source.parent/"summary/history/audit.json"),
                shifts=GAPS[model], arms=list(ARMS), layers=28, counts=[576,576],
                files={k:digest(EXP/k) if files is None else files[k] for k in FILES})


def parents(root, model, s, batch, sample, originals, proof=None):
    """Pin each O5 normal bank and recover all answers, including O5's new R1 shift."""
    audit = accepted(root,proof)
    wave = audit["stage"]
    wanted = {p["pair_id"]:{t["view_id"]+"::binary" for _,t in sample.sides(p)} for p in batch}
    refs, banks = {}, {}
    def locked(path):
        val = audit["inputs"][str(path)]
        require(path.resolve()==path and digest(path)==val,"changed O5 evidence")
        if proof is not None:
            proof[str(path)] = val
        return val
    queue = root/f"config/{wave}.queue.json"
    locked(queue)
    for job in json.loads(queue.read_bytes())["jobs"]:
        cmd = job["cmd"]
        if cmd[cmd.index("--model")+1]!=model or cmd[cmd.index("--support")+1]!=s:
            continue
        directory = root/"work"/wave/job["name"]
        require(cmd[0]=="e002.inc_history" and str(directory)==job["run"],"O5 job")
        piece = directory/"pairs.json"
        locked(piece)
        ids = set(json.loads(piece.read_bytes())) & set(wanted)
        if not ids:
            continue
        if s=="R1":
            raw = directory/"answers/history.jsonl"
            sig = locked(raw)
            with raw.open("rb") as stream:
                for n,line in enumerate(stream,1):
                    z = json.loads(line)
                    if z["source_key"]!="b" or z["arm"]!="a" or z["pair_id"] not in ids:
                        continue
                    qid = z["question_id"]
                    require(z["test"]=="inc-history" and z["key"]==["shift","a",qid] and
                            z["status"]=="passed" and z["model"]==model and z["support"]==s and
                            z["origin"]=="new" and ("b",qid) not in refs, "O5 R1 shift answer")
                    refs["b",qid] = (z,dict(file=str(raw),sha256=sig,line=n,key=z["key"]))
        certs = directory/"provenance/items.jsonl"
        locked(certs)
        with certs.open("rb") as stream:
            for line in stream:
                cert = json.loads(line)
                i,k = cert["pair_id"],cert["source_key"]
                if i not in ids:
                    continue
                require(k in h.SUP[s] and cert["model"]==model and cert["support"]==s and
                        set(cert["answers"])==wanted[i] and (i,k) not in banks, "O5 assignment")
                a = cert["banks"]["a"]
                banks[i,k] = dict(normal_sha=a["bank_sha"], prefix_sha=a["prefix_sha"])
                for qid,item in cert["answers"].items():
                    if k!="b":
                        require(item["parent"]==originals[k,qid][1] and (k,qid) not in refs,"J5 pointer")
                        refs[k,qid] = originals[k,qid]
                    else:
                        require(item["parent"] is None and (k,qid) in refs,"R1 shift missing")
                    parent = refs[k,qid][0]
                    require(parent["selection"]==item["selection"] and parent["pair_id"]==i and
                            item["selection"]["support_view_id"]==cert["ref_id"], "O5 input")
    require(len(refs)==4*len(batch) and len(banks)==2*len(batch), "O5 coverage")
    return refs,banks


def bind(receipt, model, arm, first, bank, steps):
    require(receipt["model"]==model and receipt["arm"]==arm and receipt["direct"] is first
            and receipt["steps"]==steps and all(receipt[k]==v for k,v in bank.items()), "O5 bank or O6 assignment")


def compare(row, old):
    body = json.loads(json.dumps({k:row[k] for k in h.b8.KEEP},allow_nan=False))
    require(all(body[k]==old[k] for k in h.b8.KEEP), "O5 replay drift")


@torch.no_grad()
def run(source,pairs,model,support):
    from . import inc_spacing_op as op
    from .adcopilot import ADHost
    from .qwen import QwenHost
    out = run_dir()
    root = out.parents[2]
    x = h.history(root)
    require(op.ARMS==ARMS and __debug__ and root!=x and source==root/"dataset" and
            out.parent.name in ("spacing01","spacing01b") and out.parent.parent==root/"work"
            and pairs.resolve()==out/"pairs.json","private O6 child")
    sample = h.Sample(source)
    require(sample.manifest_sha256==h.X_MANIFEST and len(sample.pairs)==360,"X")
    batch = h.selected(sample,pairs)
    donors = h.camera.allocation(sample)
    entries,_ = h.b8.index(x)
    refs = h.references(entries)
    qids = {item["view_id"]+"::binary" for p in batch for _,item in sample.sides(p)}
    prev = h.j5(x,model,wanted=qids)
    history,banks = parents(root,model,support,batch,sample,prev)
    proof = out/"provenance/spacing.json"
    store = Store(out/"answers/spacing.jsonl")
    require(not proof.exists() and not store.path.exists(),"fresh O6 only")
    write_json(proof,header(source,pairs,model,support))
    fp = digest(proof)
    ledger = Ledger("inc-spacing",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch)):
        host = ADHost() if model=="ad" else QwenHost()
        require(host.lm.text.config._attn_implementation=="sdpa" and not torch.backends.cuda.matmul.allow_tf32,
                "SDPA configuration")
        for j,p in enumerate(batch):
            first = j==0
            i = p["pair_id"]
            for mode,k in zip(h.MODES,h.SUP[support],strict=True):
                packets = h.full_inputs(host,sample,p,model,support,k,donors[i][k],history,entries,
                                        refs,ledger,h.SUP[support])
                for pack,sel,q,old,where in packets:
                    qid = q["question_id"]
                    for a in ARMS:
                        origin = ("replay" if first else "reuse") if a=="a" else "new"
                        ledger.add(tests=1,**{origin:1})
                        if origin=="reuse":
                            continue
                        with op.intervene(host.lm,pack,model,a,first) as rec:
                            row = h.answer_record(host.lm,pack,q,sel,a,support)
                        require(row["answer"]["decode_ok"], "decoder positions")
                        bind(rec,model,a,first,banks[i,k],row["answer"]["steps"])
                        if a=="a":
                            compare(row,old)
                        row.update(test="inc-spacing",model=model,arm=a,camera_mode=mode,source_key=k,
                                   origin=origin,fingerprint=fp,parent=where,receipt=rec)
                        store.put((mode,a,qid),row)
                        ledger.add(generations=1,tokens=row["answer"]["steps"])
                del packets
            progress(f"O6 {model} {support} {j+1}/{len(batch)} {len(store.keys)}")
        require(ledger.counts["tests"]==16*len(batch) and ledger.counts["generations"]==len(store.keys)
                and len(store.keys)==12*len(batch)+4, "O6 coverage")
        ledger.notes(answers=digest(store.path),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=tuple(GAPS),required=True)
    p.add_argument("--support",choices=tuple(h.SUP),required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    run(**vars(p.parse_args()))

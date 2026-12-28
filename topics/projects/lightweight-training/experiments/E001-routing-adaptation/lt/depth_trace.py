"""Independent CPU K4 replay. Reconstruct the SDPA mask bytes from K1 grid IDs.

Reads only registered evidence, prints JSON, and leaves registration to caller.
"""
import argparse
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from . import key_access_audit as k1, key_gain_audit as k2
from .control_score import digest, load_panels, read
from .score_io import FIELDS, check

# Do not import scheduling or mask logic from the operator.
OPEN = dict(core1=[], open1=list(range(28)), core4=[], open4=list(range(28)),
            early4=list(range(14)), late4=list(range(14,28)))
REPLAY = dict(core1="both", open1="tail", open4="compensate")
SOURCES = dict(**k1.MODULES,
    key_depth="d86109ce266bf2be0a06a3d6e8fc83b3a99e1a7ca1c295b5d72577ae15790384",
    key_share="9968194d3ecff72072776688d580ccd2727b7b73d4674a74650bcafe84f19be3")
# K4 imports only SOURCE and modeling_hash from key_share. K5 added other policies
# between the smoke and the full K4 snapshots. Pin the exact file for each stage.
FULL_SHARE = "ad6bab7b0bde85e6dc61db8a7b3bf25678b6639088894726f914cf452810ad92"


def share_pin(c):
    if c["label"].startswith("K4-smoke-"):
        check(c["stop"]==8 and c["panels"]==["dev1"],"K4 smoke cohort")
        return SOURCES["key_share"]
    check(c["label"].startswith("K4-") and c["stop"] is None
          and c["panels"]==["dev1","dev2"],"K4 full cohort")
    return FULL_SHARE


parse = k1.rs.parse


@lru_cache(maxsize=1024)
def mask_hashes(lengths, start, member, gain):
    """Independent little-endian BF16 mask bytes, including all padded queries."""
    n, end = max(lengths), start+64
    check(len(lengths)==4 and start>0 and min(lengths)>end and gain in (1,4)
          and len(member)==64 and sum(member)==16, "mask geometry")
    # BF16 representation of log(4), rounded from FP32 (not a factor on image queries).
    u = int(np.float32(math.log(gain)).view(np.uint32))
    log_gain = (u + 0x7fff + ((u >> 16) & 1)) >> 16
    pos = np.arange(n)
    future = pos[:,None] < pos[None,:]
    scores = np.zeros((4,n,n),dtype="<u2")
    scores[:,future] = 0xff7f  # finite BF16 minimum
    def signature():
        return sha256(scores.tobytes()).hexdigest()
    dense = signature()
    for i,length in enumerate(lengths):
        scores[i,end:length,start:end] = np.where(member,log_gain,0xff80)
    opened = signature()
    # Keep future exclusions even on hidden columns. A noncore query also
    # cannot read its own key, although the residual at that position persists.
    hidden = np.tri(64,dtype=bool) & ~np.asarray(member,dtype=bool)
    scores[:,start:end,start:end][:,hidden] = 0xff80  # negative infinity
    return dict(dense=dense, open=opened, core=signature())


def verify_record(r, arm, slots, core, start, lengths):
    q = slots[-1]
    idx = q["idx"]
    check(arm in OPEN and r["arm"]==arm and r["layers"]==list(range(28))
          and r["applied"]==["open" if i in OPEN[arm] else "core" for i in range(28)],
          "K4 decoder sequence")
    gain = int(arm[-1])
    check(q["meta"]["key_depth"]==dict(arm=arm,core=core,active=core,gain=gain,
          inner_gain=1,open_layers=OPEN[arm]), "policy mismatch")
    check(r["lengths"]==lengths and r["start"]==start and r["end"]==start+64
          and re.fullmatch("[0-9a-f]{64}",r["logits"]), "K4 spans or logits digest")
    expected = mask_hashes(tuple(lengths),start,tuple(i in core for i in idx),gain)
    check(r["masks"]==expected,"K4 mask mismatch")


def receipt(root, d, *, depth):
    label = k2.passed(root,d)
    reg = read(k1.EXP/"results/runs"/(d.name+".json"))
    c, res, ledger = [read(d/(f+".json")) for f in ("config","result","evidence")]
    check(reg["config_hash"]==digest(d/"config.json") and reg["working_tree_hash"]==c["source_hash"]
          and reg["evidence"][0]["sha256"]==digest(d/"evidence.json") and label==c["label"]
          and reg["parent_run_ids"]==c["parents"] and res["complete"] and res["cache_writes"]==0
          and reg["acceptance"]["weights"]==res["weights"],"registration mismatch")
    for key in ["config.json","result.json","pred.jsonl","layouts.jsonl.gz","exit.json"] + (
            ["depth.jsonl"] if depth else []):
        check(ledger[key]==dict(sha256=digest(d/key),size=(d/key).stat().st_size),"evidence "+key)
    src = Path(c["source_dir"])
    check(digest(src/"sha256.json")==c["source_hash"],"source snapshot")
    frozen = read(src/"sha256.json")
    for module in ("host","learn","worker",*(SOURCES if depth else k1.MODULES)):
        key = "lt/"+module+".py"
        pin = share_pin(c) if depth and module=="key_share" else SOURCES.get(module,frozen[key])
        check(digest(src/key)==frozen[key]==pin, "source "+key)
    check(c["action"]=="eval" and c["deterministic"] and c["require_cache"] and c["micro_eval"]==4
          and c["fields"]==list(FIELDS) and c["k"]==64 and c["slots"]==[0] and c["ref_k"]==[16]
          and c["arch"]=="m512" and c["side"]==448 and c["taps"]==[16]
          and c["model_revision"]==k1.rs.MODEL and c["dataset_revision"]==k1.rs.DATA
          and c["start"]==0 and c["stride"]==1 and c["attention"]=="sdpa"
          and c["precision"]=="BF16 host / FP32 adapter"
          and c["manifests"]=={str(root/"manifests"/(p+".jsonl")):k1.rs.LOCKS[p] for p in c["panels"]},
          "protocol mismatch")
    return c, res, ledger


def anchors(root, w, base, rows, target=None):
    """Read the two registered K1 shards for the same weight and base route."""
    check(digest(k2.CONFIG)==k2.CONFIG_SHA, "K1 run mapping changed")
    job, = [j for j in read(k2.CONFIG)["jobs"] if j["label"]==f"K2-{w}-{base}-16"]
    result = [dict() for _ in rows]
    for shard,run in enumerate(job["parents"]):
        d = root/"runs"/run
        c,res,_ = receipt(root,d,depth=False)
        check(c["label"]==f"K1-{w}-{base}-{shard}" and c["key_access"]==base
              and c["adapter"]=="k1_"+w and c["stop"] is None and c["panels"]==list(k1.DEVS)
              and c["init"]==job["init"] and res["processed"]==384, "wrong K1 shard")
        if target is not None:
            cfg,weights = target
            check(run in cfg["parents"] and weights==res["weights"]
                  and all(cfg[k]==c[k] for k in ("env_hash","init","init_sha256","seed")), "K1 lineage")
        with gzip.open(d/"layouts.jsonl.gz") as layouts, (d/"pred.jsonl").open("rb") as preds:
            for j,row in enumerate(rows):
                for a,route in enumerate(c["routes"]):
                    t = parse(next(layouts))
                    lines = [next(preds) for _ in FIELDS]
                    key = route.split("__")[1]
                    if key not in REPLAY.values():
                        continue
                    data = [parse(x) for x in lines]
                    check(key not in result[j] and t["id"]==j*len(c["routes"])+a and t["route"]==route
                          and t["view_id"]==row["view_id"] and all(
                          p["run_id"]==run and p["route"]==route and p["layout_id"]==t["id"]
                          and p["question_id"]==row["questions"][f]["question_id"] and p["field"]==f
                          for p,f in zip(data,FIELDS,strict=True)), "K1 request order")
                    result[j][key] = (t,data)
            if len(rows)==384:
                check(not layouts.read() and not preds.read(),"extra K1 evidence")
    return result


def geometry(tok, row, old):
    check(old.keys()==set(REPLAY.values()),"incomplete K1 controls")
    layout, data = old["both"]
    ref,q = layout["slots"]
    core = q["meta"]["key_access"]["core"]
    for key,(t,_) in old.items():
        expected = dict(name=q["meta"]["name"],hw=[16,16],k=64,key_access=k1.policy(q["idx"],core,key))
        check(t["slots"]==[ref,dict(q,meta=expected)] and t["positions"]==layout["positions"],
              "K1 controls differ in inputs")
    starts,lengths = set(),[]
    for f,p,sig in zip(FIELDS,data,layout["positions"],strict=True):
        question = row["questions"][f]
        offsets = k1.fo.tokens(tok,question["prompt"],1)
        starts.add(offsets[1]+15)
        check(k1.fo.positions(offsets,layout["slots"],16)==(sig,p["length"])
              and p["prompt_sha256"]==sha256(question["prompt"].encode()).hexdigest()
              and p["support_view_ids"]==row["support_view_ids"][:1] and p["kq"]==64
              and p["kr"]==[16] and p["kextra"]==0 and p["target"]==question["target"]
              and p["option_order"]==list(question["option_ids"].values()), "K1 positions or question")
        lengths.append(p["length"])
    start, = starts
    return core,start,lengths


def replay(arm, observed, reference, run, adapter, route, lid, tok):
    for p,anchor in zip(observed,reference,strict=True):
        expected = dict(anchor,run_id=run,adapter=adapter,route=route,layout_id=lid)
        check(tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"]
              and len(p["logits"])==len(anchor["logits"]) and all(map(math.isfinite,p["logits"])),
              "invalid prediction")
        if arm not in REPLAY:
            expected.update({key:p[key] for key in ("first_id","pred","logits")})
        check(expected==p,"K1 replay or request drift "+p["question_id"]+" "+arm)


@lru_cache(maxsize=1)
def tokenizer():
    check(digest(k1.fo.TOKENIZER)==k1.rs.TOKENIZER, "tokenizer")
    return Tokenizer.from_file(str(k1.fo.TOKENIZER))


def verify(d):
    """Verify one complete six-arm registered run, either smoke or formal."""
    root, d = Path(os.environ["LT_ROOT"]), Path(d)
    c,res,evidence = receipt(root,d,depth=True)
    smoke = c["label"].startswith("K4-smoke-")
    base,w = c["key_depth"],c["adapter"].removeprefix("k4_")
    label = f"K4-smoke-{base}" if smoke else f"K4-{w}-{base}"
    size = 8 if smoke else 384
    check(base in k1.ROUTES and w in k1.WEIGHTS and (not smoke or w=="wide")
          and c["label"]==label and c["adapter"]=="k4_"+w and c["depth_version"]=="depth-v1"
          and c["stop"]==(8 if smoke else None) and c["panels"]==(["dev1"] if smoke else list(k1.DEVS))
          and len(c["routes"])==6 and set(c["routes"])=={base+"__"+a for a in OPEN}
          and res["processed"]==size and res["predictions"]==size*24 and res["layouts"]==size*6
          and res["cache_hits"]==size*2, "K4 coverage")
    plan = "configs/k4-smoke.json" if smoke else "configs/k4.json"
    source = Path(c["source_dir"])
    check(digest(source/plan)==read(source/"sha256.json")[plan]==digest(k1.EXP/plan), "K4 plan drift")
    spec = read(source/plan)
    job, = [j for j in spec["jobs"] if j["label"]==label]
    expected = {**spec["common"],**job}
    check(all(c[k]==v for k,v in expected.items() if k!="parents")
          and set(c["parents"])==set(job["parents"])|{Path(c["init"]).parent.name}, "K4 plan mismatch")
    tok = tokenizer()
    rows = sum(load_panels(root/"manifests",c["panels"],1,[]).values(),[])[:size]
    check(len(rows)==len({r["group_id"] for r in rows})==size,"K4 manifest coverage")
    controls = anchors(root,w,base,rows,(c,res["weights"]))
    with gzip.open(d/"layouts.jsonl.gz") as layouts, (d/"pred.jsonl").open("rb") as preds, (
            d/"depth.jsonl").open("rb") as trace:
        for j,(row,old) in enumerate(zip(rows,controls,strict=True)):
            core,start,lengths = geometry(tok,row,old)
            t = parse(next(trace))
            check(t["view_id"]==row["view_id"] and t["questions"]==[
                row["questions"][f]["question_id"] for f in FIELDS], "K4 trace order")
            for i,(r,route) in enumerate(zip(t["records"],c["routes"],strict=True)):
                arm = route.split("__")[1]
                lid = j*6+i
                layout = parse(next(layouts))
                reference,answers = old[REPLAY.get(arm,"both")]
                ref,q = reference["slots"]
                check(q["meta"]["name"]==base and layout==dict(reference,id=lid,route=route,
                      slots=[ref,dict(q,meta=dict(name=base,hw=[16,16],k=64,
                      key_depth=layout["slots"][-1]["meta"]["key_depth"]))]), "K4 input drift")
                verify_record(r,arm,layout["slots"],core,start,lengths)
                replay(arm,[parse(next(preds)) for _ in FIELDS],answers,d.name,c["adapter"],route,lid,tok)
        check(not layouts.read() and not preds.read() and not trace.read(), "K4 trailing records")
    return dict(label=label,run=d.name,groups=size,calls=size*6*28,replay=size*4*len(REPLAY),
                depth_sha256=evidence["depth.jsonl"]["sha256"],source=SOURCES["key_depth"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    smoke = p.parse_args().smoke
    names = ([f"K4-smoke-{b}" for b in k1.ROUTES] if smoke else
             [f"K4-{w}-{b}" for w in k1.WEIGHTS for b in k1.ROUTES])
    found = {}
    for path in (k1.EXP/"results/runs").glob("*.json"):
        reg = read(path)
        label = reg.get("label")
        if label in names and reg["status"]=="passed":
            check(label not in found,"duplicate K4 run "+label)
            found[label] = Path(os.environ["LT_ROOT"])/"runs"/path.stem
    check(found.keys()==set(names),"missing K4 registration "+str(sorted(set(names)-found.keys())))
    print(json.dumps([verify(found[n]) for n in names],sort_keys=True))


if __name__ == "__main__":
    main()

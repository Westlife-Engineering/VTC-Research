"""Check the stand-alone, label-free public candidate on preselected T8 traces."""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

from .cohort import Sample
from .config import digest, run_dir
from .inc_account import table, verify_source
from .inc_candidate import Gate, inspect_image, prepare_reference
from .inc_cascade_check import jobs
from .records import Store
from .runlog import Ledger, stage, write_json

ARMS=("R1","R2")


def plan(root,support):
    assert support in ARMS
    base=root/"summary"
    chosen={}
    gates={}
    meta={}
    for folder,leaf in (("hot","cases.csv"),("exit","folds.csv")):
        file=base/folder/leaf
        lock=file.parent/"audit.json"
        proof=json.loads(lock.read_bytes())
        assert proof["manifest"]==digest(root/"dataset/data/MANIFEST.sha256")
        meta[str(lock)]=digest(lock)
        meta[str(file)]=digest(file)
        assert proof["sha"][leaf]==meta[str(file)]
        with file.open() as f:
            for row in csv.DictReader(f):
                if row["support"]!=support:
                    continue
                if folder=="exit":
                    if row["policy"]=="frozen":
                        gate=Gate.from_row(row)
                        assert gates.setdefault(row["product"],gate)==gate
                    continue
                if row["arm"]!="fixed28":
                    continue
                path="stop" if int(row["early"]) else "alarm" if int(row["alarm"]) else "clear"
                key=row["role"],path
                if key not in chosen or row["pair_id"]<chosen[key]["pair_id"]:
                    chosen[key]=row
    assert len(chosen)==6 and len(gates)==18
    return chosen,gates,meta


def selected(root,s):
    return sorted({z["pair_id"] for z in plan(root,s)[0].values()})


def accepted(root,sample,s):
    chosen,gates,meta=plan(root,s)
    audit=json.loads((root/"summary/hot/audit.json").read_bytes())
    by={p["pair_id"]:p for p in sample.pairs}
    replay=[]
    for (role,path),z in sorted(chosen.items()):
        pid=z["pair_id"]
        p=by[pid]
        v=p["visible" if role=="V" else "normal"]["view_id"]
        rid=p["support"][s]
        src=root/"work/hot01"/z["worker"]/"answers/hot.jsonl"
        meta[str(src)]=digest(src)
        assert meta[str(src)]==audit["inputs"][str(src)]
        with src.open() as f:
            row,=[r for r in map(json.loads,f) if r["key"]==[s,v]]
        assert row["pid"]==pid and row["rid"]==rid and row["status"]=="passed"
        q=sample.by_question[v+"::type"]
        answers=[{k:value for k,value in x["response"].items() if k not in ("row_hashes","positions")}
                 for x in row["seq"] if x["arm"]=="fixed28"]
        assert len(answers)==3 and answers[0]==answers[1]==answers[2]
        menu={k:q["menu"][k] for k in "ABCDEFGHI"}
        replay.append(dict(pid=pid,role=role,path=path,view=v,support=s,rid=rid,menu=menu,
                           product=p["product"],gate=asdict(gates[p["product"]]),expected=answers[0]))
    return replay,meta


def fingerprint(root,sample,s):
    keys,hashes=accepted(root,sample,s)
    return dict(schema="e002/entry-v1",support=s,manifest=sample.manifest_sha256,
                inputs=hashes,samples=keys,code=digest(__file__))


def run(source,pairs,support):
    from .qwen import QwenHost
    out=run_dir()
    root=source.resolve().parent
    assert out.parents[1]==root/"work" and pairs.resolve()==out/"pairs.json"
    assert selected(root,support)==json.loads(pairs.read_bytes())
    sample=Sample(source)
    meta=fingerprint(root,sample,support)
    info=out/"provenance/entry.json"
    write_json(info,meta)
    fp=digest(info)
    db=Store(out/"answers/entry.jsonl")
    assert not db.keys
    ledger=Ledger("inc-entry",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,requested=len(meta["samples"])):
        host=QwenHost()
        for z in meta["samples"]:
            ref=prepare_reference(host,sample.support_image(z["rid"]))
            query=sample.data/sample.items[z["view"]]["image"]
            gate=Gate(**z["gate"])
            result=inspect_image(host,query,ref,z["menu"],gate)
            actual=json.loads(json.dumps(result,allow_nan=False))
            assert actual==z["expected"], (support,z["view"])
            db.put((support,z["view"]),dict(test="entry",fingerprint=fp,response=actual))
            ledger.add(inspections=1,binary=int(actual["binary"] is not None),type=int(actual["alarm"]))
        ledger.notes(sha=digest(db.path))


def check(root,stage,out):
    root=root.resolve(strict=True)
    assert out.resolve().parent==root/"summary" and not out.exists()
    sample=Sample(root/"dataset")
    spec=json.loads((root/f"config/{stage}.queue.json").read_bytes())
    snap=verify_source(root,stage,spec)
    hashes={str(root/f"provenance/{stage}/source.tar.gz"):snap["tar_sha256"]}
    rows=[]
    for folder,ids,s,files,cmd in jobs(root,stage,sample.manifest_sha256,hashes,"e002.inc_candidate_check"):
        assert selected(root,s)==ids
        meta=fingerprint(root,sample,s)
        hashes.update(meta["inputs"])
        info=folder/"provenance/entry.json"
        assert json.loads(info.read_bytes())==meta
        path=folder/"answers/entry.jsonl"
        timing=folder/"logs/timing.jsonl"
        keys={z["view"]:z for z in meta["samples"]}
        for p in (info,path,timing):
            hashes[str(p)]=digest(p)
        last=json.loads(timing.read_bytes().splitlines()[-1])
        assert last["status"]=="passed" and last["event"]=="end" and last["name"]=="inc-entry"
        assert last["notes"]["sha"]==hashes[str(path)] and last["fingerprint"]==hashes[str(info)]
        for b in path.read_bytes().splitlines():
            t=json.loads(b)
            a=t["response"]
            assert t["fingerprint"]==hashes[str(info)] and t["key"][0]==s and t["status"]=="passed"
            z=keys.pop(t["key"][1])
            assert a==z["expected"]
            rows.append(dict(support=s,role=z["role"],path=z["path"],product=z["product"],
                             pair_id=z["pid"],g16=a["g"],depth=a["depth"],alarm=int(a["alarm"]),
                             binary=int(a["binary"] is not None),type=int(a["type"] is not None),
                             quadrant=a["quadrant"],matched_calls=3,record_sha256=sha256(b).hexdigest()))
        assert not keys
    assert len(rows)==12 and len({(z["support"],z["role"],z["path"]) for z in rows})==12
    out.mkdir()
    table(out/"checks.csv",rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),stage=stage,n=len(rows),
              manifest=sample.manifest_sha256,inputs=hashes,sha={"checks.csv":digest(out/"checks.csv")},
              module=digest(__file__),scope="Purposive replay only, no quality, calibration or timing claim."))
    print("Verified",len(rows),"single-image calls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","out","source","pairs"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--stage")
    p.add_argument("--support",choices=ARMS)
    args=p.parse_args()
    assert __debug__
    if args.root:
        check(args.root,args.stage,args.out)
    else:
        run(args.source,args.pairs,args.support)

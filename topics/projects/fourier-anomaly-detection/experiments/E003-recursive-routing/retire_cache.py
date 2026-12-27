"""One-off E003 closeout. Retire only authenticated R01 scratch. No model or job launch."""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import sys
import uuid

from control import E, R, get, put, now, sha, lock, occupied, holding, disks, environment_ok
from study import registered
from verify_run import state_for
from launch import BASE

CACHE=R/"cache/prompts"
RECEIPT=R/"provenance"/"retired-R01.json"
HEADERS=R/"provenance"/"R01-cache-headers.jsonl.gz"
INTENT=R/"provenance"/"retire-R01-intent.json"
STAMPS={"inputs","mask","pos","query","qpos","a","nn","layer8","layer16","layer24","similarity"}


def sync_directory(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_intent(index_file,n,found):
    """Never accept missing inputs before the complete header archive was committed."""
    fingerprint(HEADERS)
    evidence=dict(cache_index=sha(index_file),header_sha=sha(HEADERS),
                  header_bytes=HEADERS.stat().st_size,files=n)
    if not INTENT.exists():
        assert n==found
        sync_directory(HEADERS.parent)
        put(INTENT,evidence,new=True)
    sync_directory(INTENT.parent)
    assert get(INTENT)==evidence
    return sha(INTENT)


def safe():
    assert environment_ok() and R.resolve()==R and CACHE.resolve()==CACHE
    assert (R/"state/stop").is_file() and holding()
    closing=get(E/"results/closure.json")
    assert closing["mode"]=="all_hashes_except_sealed"
    assert closing["deadline"]==sha(R/"state/deadline.json")
    assert closing["handover"]["stop_sha256"]==sha(R/"state/stop")
    assert not closing["time_evidence"]["unbounded"]
    assert closing["time_evidence"]["status"] in ("within_limit","within_limit_with_release_bounds")
    assert not any(occupied(k) for k in ("workers","scheduler","timing","watcher"))
    assert all(get(p)["status"]!="running" for p in (R/"analyses").glob("*.json"))
    for p in (R/"queue").glob("*.json"):
        state=get(R/"runs"/get(p)["run_id"]/"state.json")
        assert state["status"] in ("verified","failed","incomplete"),p
    assert not (R/"state/opened-B.json").exists() or (R/"state/closed-B.json").is_file()
    assert not RECEIPT.exists()
    return disks(peak=50_000_000,enforce=True)


def location(sid):
    k=hashlib.sha256(sid.encode("utf-8")).hexdigest()
    return CACHE/k[:2]/(k+".safetensors")


def fingerprint(p):
    a=p.lstat()
    assert p.resolve()==p and p.is_file() and a.st_uid==os.getuid() and a.st_nlink==1
    return a.st_ino,a.st_mtime_ns,a.st_size


def identify(sid,item):
    p=location(sid)
    mark=fingerprint(p)
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==item["file"] and len(raw)==mark[-1]
    n=int.from_bytes(raw[:8],"little")
    assert 0<n<15000
    meta=json.loads(raw[8:8+n])
    info=meta.pop("__metadata__")
    assert info["id"]==sid and info["model"]==BASE and set(meta)==STAMPS
    assert max(t["data_offsets"][1] for t in meta.values())==len(raw)-8-n
    return p,mark,dict(key=p.stem,nbytes=len(raw),file=item["file"],
                       header=base64.b64encode(raw[:8+n]).decode("ascii"))


def publish_headers(path):
    # Never replace an existing archive or unlink a foreign partial.
    assert path.parent==HEADERS.parent and path!=HEADERS
    fingerprint(path)
    os.link(path,HEADERS,follow_symlinks=False)
    assert path.samefile(HEADERS)
    path.unlink()
    sync_directory(HEADERS.parent)


def retire():
    if not __debug__:
        raise RuntimeError("retirement requires Python assertions")
    before=safe()
    root,f,state=state_for("R01")
    assert state["status"]=="verified" and f["config"]["write_cache"]
    record=registered(root,"R01",state["receipt"],"review.json")
    index_sha=record["acceptance"]["cache_index"]
    assert sha(root/"cache_index.json")==get(root/"review.json")["cache_index"]==index_sha
    index=get(root/"cache_index.json")
    assert len(index)==12221 and set(f["config"]["samples"])=={"A","calibration"}
    assert all(row["id"]==sid and len(row["file"])==64 for sid,row in index.items())
    expected={location(sid) for sid in index}
    path=HEADERS.with_name(HEADERS.name+"."+uuid.uuid4().hex+".part")
    # Keep the original serialized headers. Safetensors metadata order may differ across rebuilds.
    verified={}
    if not HEADERS.exists():
        assert not INTENT.exists()
        assert {p for p in CACHE.rglob("*") if not p.is_dir()}==expected
        with gzip.open(path,"xt",encoding="utf-8",compresslevel=4) as out:
            for j,(sid,item) in enumerate(sorted(index.items()),1):
                place,signature,q=identify(sid,item)
                verified[place]=(signature,q)
                out.write(json.dumps(q,separators=(",",":"))+"\n")
                if not j%1000:
                    print("authenticated",j,flush=True)
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        publish_headers(path)
    matched={}
    with gzip.open(HEADERS,"rt",encoding="utf-8") as stream:
        for row in stream:
            entry=json.loads(row)
            k=entry["key"]
            assert k not in matched
            matched[k]=entry
    assert len(matched)==len(index)
    assert not ({p for p in CACHE.rglob("*") if not p.is_dir()}-expected)
    targets={}
    for sid,item in index.items():
        p=location(sid)
        assert matched[p.stem]["file"]==item["file"]
        if p.is_file():
            if p in verified:
                mark,record=verified[p]
            else:
                _,mark,record=identify(sid,item)
            assert record==matched[p.stem]
            targets[p]=mark
    assert sha(root/"cache_index.json")==index_sha
    intent=durable_intent(root/"cache_index.json",len(index),len(targets))
    safe()
    for p,mark in targets.items():
        assert fingerprint(p)==mark
        p.unlink()
    for d in sorted({p.parent for p in expected}):
        if d.exists():
            assert d.resolve()==d and not any(d.iterdir())
            d.rmdir()
    if CACHE.exists():
        CACHE.rmdir()
    outcome=dict(utc=now(),run=root.name,cache_index=sha(root/"cache_index.json"),n=len(index),
                 files_removed=len(targets),previously_absent=len(index)-len(targets),
                 total_bytes=sum(x["nbytes"] for x in matched.values()),header_path=str(HEADERS),
                 header_sha=sha(HEADERS),header_bytes=HEADERS.stat().st_size,before=before,after=disks(enforce=True),
                 intent=intent,code=sha(E/"retire_cache.py"))
    put(RECEIPT,outcome,new=True)
    sync_directory(RECEIPT.parent)
    print(outcome)


if __name__=="__main__":
    assert sys.argv[1:]==["retire-R01-after-stop"]
    with lock("cache-retirement"):
        retire()

"""Read-only check of V12 and V13 AD2 replay metadata, local evidence and links.

From this experiment run 'python -B vten/replay_check.py' on gpu39.
No dataset access, reruns, writes, model calls or score computation.
"""
from pathlib import Path
import json,hashlib

assert __debug__, "run without -O"
base=Path.home()/"vtc-runs/industrial-ad-evidence/E001-budgeted-evidence/runs"
root=Path("results/runs")
records={k.stem:json.loads(k.read_text()) for k in root.glob("*.json")}
tags=("V12b-336","V12b-392","V12c-positions","V12c-area","V12c-score",
      "V13b-positions","V13c-control","V13c-area","V13c-score")
dataset="MVTec-AD-2@P0-13d63d8f+P2b-ea3732f7"


def unique(tag):
    jobs=[k for k,v in records.items() if v.get("tag")==tag]
    assert len(jobs)==1,tag
    return jobs[0]


mapping={unique(tag):unique(tag+"-A2") for tag in tags}


def info(name,k):
    return json.loads((base/name/(k+".json")).read_text())


def read(name,k):
    raw=(base/name/k).read_bytes()
    f=info(name,"artifacts")[k]
    assert len(raw)==f["size_bytes"] and hashlib.sha256(raw).hexdigest()==f["sha256"]
    return raw


def replace(s):
    for i,j in mapping.items():
        s=s.replace(i,j)
    return s


for old,new in mapping.items():
    a=info(old,"config")
    b=info(new,"config")
    assert a["manifest_sha256"]==b["manifest_sha256"]=="872e665cf01aab6a4f2d6260cd09386d465844a3cf711877ecff8aa5e6c3b63d"
    assert b["dataset"]==dataset==records[new]["dataset_revision"]
    assert records[old]["dataset_revision"].startswith("Real-IAD")
    assert b["parent_run_ids"]==records[new]["parent_run_ids"]==[mapping.get(k,k) for k in a["parent_run_ids"]]+[old]
    assert all(a[k]==b[k] for k in ("manifest","model","split","role_receipts","setup"))
    assert b["launch"]==replace(a["launch"]).replace(a["tag"],b["tag"]).replace(" -- "," --dataset "+dataset+" --parent "+old+" -- ")
    summary=json.loads(replace(read(old,"summary.json").decode()))
    if a["tag"]=="V12c-score":
        assert summary["report"]=="V11 conventions. Predictions use six equal D26b2 heads only at low peaks."
        summary["report"]=summary["report"].replace("D26b2","source")
    assert summary==json.loads(read(new,"summary.json"))
    files=set(info(old,"artifacts"))
    assert files==set(info(new,"artifacts"))
    targets=files-{"config.json","tracked.diff","attempt.json","source.json","stdout.log","summary.json"}
    assert all(read(old,f)==read(new,f) for f in targets)
    for f in targets:
        if f.startswith(("V12","V13")) and f.endswith(".csv"):
            assert (Path("results/vten")/f).read_bytes()==read(new,f)
    print(f'| {a["tag"]} | [原登记](../runs/{old}.json) | [重放](../runs/{new}.json) | {len(targets)} |')

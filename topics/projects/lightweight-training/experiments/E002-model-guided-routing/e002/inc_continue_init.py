"""Create a child outside git. Never write to the registered discovery parent."""
from datetime import datetime,timezone
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import uuid

from .config import EXP,digest
from .inc_close import confirm
from .inc_dispatch import audit,DISPATCH_FLOOR
from .runlog import write_json


def verify_child(x,z):
    record=EXP/"results/runs"/(x.name+".json")
    doc=confirm(record,x,False)
    manifest=x/"MANIFEST.increment.sha256"
    assert digest(manifest)==doc["acceptance"]["archive_sha256"]
    files=dict(line.split("  ",1)[::-1] for line in manifest.read_text().splitlines())
    selected={k:v for k,v in files.items() if k.startswith("dataset/") or k=="config/all.json"}
    assert len(selected)==1272
    for k,h in selected.items():
        assert (x/k).resolve()==x/k and (z/k).resolve()==z/k and digest(x/k)==digest(z/k)==h
    return dict(parent=str(x),run_id=x.name,verified=len(selected),parent_manifest=digest(manifest),
                record=digest(record),data=digest(z/"dataset/data/MANIFEST.sha256"))


def freeze():
    return "".join(s+"\n" for s in sorted({f"{p.name}=={p.version}" for p in importlib.metadata.distributions()}))


def initialize():
    os.umask(0o077)
    assert __debug__ and socket.gethostname()=="gpu41"
    x=Path(json.loads((EXP/"results/increment/manifest.json").read_text())["roots"]["X"])
    assert shutil.disk_usage(x).free>DISPATCH_FLOOR+2_000_000_000
    cfg=json.loads((x/"provenance/initial.json").read_text())
    assert cfg["head"]==subprocess.check_output(["git","-C",str(EXP),"rev-parse","HEAD"]).decode().strip()
    assert cfg["plan_sha256"]==digest(EXP/"PLAN.md") and (x/"provenance/pip.freeze").read_text()==freeze()
    z=x.parent/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-gpu41-"+uuid.uuid4().hex)
    z.mkdir()
    for f in ("config","summary","work","acceptance","provenance","logs","tmp","progress"):
        (z/f).mkdir()
    shutil.copytree(x/"dataset",z/"dataset")
    shutil.copy2(x/"config/all.json",z/"config/all.json")
    for item in ("PLAN.md","pilot.json"):
        shutil.copy2(EXP/item,z/"provenance"/item)
    (z/"provenance/pip.freeze").write_text(freeze())
    cfg.update(run=str(z),run_id=z.name,parent_run_ids=[x.name],parent=str(x),linked_run=str(x),
               stage="Tier 3 continuation, read-only X, predeclared V1/V7 and followups")
    write_json(z/"provenance/initial.json",cfg)
    write_json(z/"acceptance/parent.json",verify_child(x,z))
    audit(z,cfg["cards"],"initial")
    print(z)


if __name__=="__main__":
    initialize()

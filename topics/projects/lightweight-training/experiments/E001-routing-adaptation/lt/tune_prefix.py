"""Compare the shared V1 / V2 training prefix before interpreting exposure effects."""
import csv
import gzip
import hashlib
import json
import sys
from itertools import islice

import torch

from .records import REGISTER, labels, read
from .host import tensor_hash
from .locks import digest
from .score_io import check
from .tune_audit import FEATURES


def state_hash(obj):
    def encode(x):
        if torch.is_tensor(x):
            return [str(x.dtype),list(x.shape),tensor_hash(x.reshape(-1))]
        if isinstance(x,dict):
            return {k:encode(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):
            return [encode(v) for v in x]
        return x
    return hashlib.sha256(json.dumps(encode(obj),sort_keys=True,allow_nan=False,
                                   separators=(",",":")).encode()).hexdigest()


def prefix(d):
    audit=read(d/"evidence.json")
    check(read(REGISTER/(d.name+".json"))["status"]=="passed","run status")
    for name in ["config.json","inputs.jsonl.gz","updates.jsonl","stream.json","step-00000.pt","step-00048.pt"]:
        check(audit[name]["sha256"]==digest(d/name),f"hash mismatch {d}/{name}")
    cfg=read(d/"config.json")
    stream=read(d/"stream.json")
    with gzip.open(d/"inputs.jsonl.gz","rt") as f:
        observed=[json.loads(line) for line in islice(f,384)]
    updates=[json.loads(line) for line in (d/"updates.jsonl").read_text().splitlines()[:48]]
    check(len(observed)==384 and len(updates)==48,"prefix too short")
    for i,v in enumerate(observed):
        check(v["step"]==i//8 and v["i"]==i and v["epoch"]==0 and len(v["ce"])==3 and
              all(v[k]==value for k,value in stream[i].items()),"stream mismatch")
    keys=("step","ce","lr","grad","up","down")
    stats=[{k:u[k] for k in keys} for u in updates]
    check([u["step"] for u in stats]==list(range(1,49)),"step order")
    result=dict(init=cfg["init_sha256"],inputs=state_hash(observed),updates=state_hash(stats))
    for step in (0,48):
        snap=torch.load(d/f"step-{step:05d}.pt",map_location="cpu",weights_only=False)
        check(snap["step"]==step and snap["stream"]==digest(d/"stream.json"),"step or stream")
        for k in ("weights","opt","scheduler"):
            result[f"{k}_{step}"]=state_hash(snap[k])
    return result


def main():
    out=[]
    for f in FEATURES:
        dirs=labels(*(t+f for t in ("V1-","V2-fresh-","V2-repeat-")))
        rows=[prefix(d) for d in dirs]
        for k in rows[0]:
            check(len(set(v[k] for v in rows))==1,f"prefix differs for {f} / {k}")
        out.append(dict(feature=f,v1=dirs[0].name,fresh=dirs[1].name,repeat=dirs[2].name,**rows[0]))
    w=csv.DictWriter(sys.stdout,fieldnames=list(out[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(out)


if __name__=="__main__":
    main()

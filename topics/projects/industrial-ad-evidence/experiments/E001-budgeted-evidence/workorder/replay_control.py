"""Q12a. Isolated text-only MG01 replay; verify controls only after writing all answers."""
import os
from pathlib import Path

import torch

from common import OUT,parent_file,read_jsonl,save,sha
from engine import Engine
from scorecard import parents,read,table
from workorder.manifest import examples,GENERATOR,HISTORICAL
from workorder.gold import text_read


@torch.inference_mode()
def main():
    src,old = parents()[:2]
    p = parent_file(src,"prompts.jsonl")
    assert p==Path(os.environ["IED_MANIFEST"]) and sha(p.read_bytes())==read(src)["sha"]
    assert read(src)["source"]==GENERATOR and old==HISTORICAL
    jobs = read_jsonl(p)
    assert jobs==examples()
    e = Engine()
    results = []
    for q in jobs:
        out = text_read(e,q["prompt"])
        assert len(out)==4
        results.append(out)
    rows = []
    for q,(a,b,y,n) in zip(jobs,results,strict=True):
        i,work,swap = q["note"],q["inspect"],q["swap"]
        truth = (work==i%2)
        rows.append(dict(note=i,inspect=work,swap=swap,yes=int(truth) if i<4 else "",gap=a-b,
                         first=y,ok=int(y==(9454 if truth else 2753)) if i<4 else "",length=n))
    table("gold.csv",rows)
    history = read(old)
    prev = [z for group in history["values"] for z in group]
    assert len(prev)==len(results)==20
    ok = sum(x==y for x,y in zip(prev,results,strict=True))
    exact = parent_file(old,"gold.csv").read_bytes()==(OUT/"gold.csv").read_bytes()
    assert ok==20 and exact
    save("summary.json",dict(inputs=parents(),values=results,questions=len(results),identical=ok,
                             same_csv=exact,manifest=sha(p.read_bytes()),script=GENERATOR))


if __name__=="__main__":
    main()

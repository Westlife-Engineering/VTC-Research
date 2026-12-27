"""NH02. Which of the original co-located questions use the automatically preserved detail?"""
import json
import sys
import time

import numpy as np
import torch

from attentionqa.mass import representation
from common import OUT,expired,save
from contrast.language import Sharded
from engine import Engine,tensor_hash
from multitask.panel import panel
from multitask.read import prepare
from multitask.vqa import Answer,template
from reallocateqa.automatic import GRID,BLOCKS,SEED,decide
from reallocateqa.plan import pieces
from reallocateqa.measure import pooling
from scorecard import parents,read

SITES = ("own","mirror")
ARMS = ("mean","normal",*(s+"."+k for s in SITES for k in ("detail","repeat","normal")))


def locations(dist):
    peak = np.asarray(dist)[GRID].max(1).astype(np.float64)
    chosen = decide(peak,peak[BLOCKS].sum(1))
    # Same radial profile, sizes, absolute grid resolution and total budget.
    rev = lambda arr:sorted(48-j for j in arr)
    mirror = dict(hot=rev(chosen["hot"]),coarse=sorted(rev(a) for a in chosen["coarse"]))
    return dict(own=chosen,mirror=mirror)


def variants(v,n,layout):
    yield "mean",*representation(v,"mean")
    yield "normal",*representation(n,"mean")
    for side in SITES:
        pieces_ = pieces(layout[side],"hot")
        (fine,repeat),ix,_ = pooling(v,pieces_)
        (ref,_),iy,_ = pooling(n,pieces_)
        assert torch.equal(ix,iy)
        yield side+".detail",fine,ix
        yield side+".repeat",repeat,ix
        yield side+".normal",ref,ix


@torch.inference_mode()
def main():
    model,part,src = sys.argv[1:]
    ids = parents()
    jobs = panel(ids[0],part,src)
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    begin = time.monotonic()
    with (OUT/"multi.jsonl").open("x") as f:
        for i,r in enumerate(jobs):
            expired()
            im,p,n,z = prepare(e,r)
            design = locations(z.tolist())
            ts = [template(e,p,im,q["prompt"],not i) for q in r["questions"]]
            data = dict(image=r["sha256"],id=r["id"],reference=r["reference_sha256"],visual=tensor_hash(p["visual"]),
                        refvis=tensor_hash(n["visual"]),repair=p["repair"],normal_repair=n["repair"],design=design,
                        template=[t["template"] for t in ts],values=z.tolist(),arms={})
            for k,v,ix in variants(p["visual"],n["visual"],design):
                assert len(ix)==49
                ans = rd.run(p,ts,v,ix,k,(0,len(ts)-1) if not i else ())
                data["arms"][k] = dict(content=tensor_hash(v),selected=ix.tolist(),answers=ans)
            assert tuple(data["arms"])==ARMS
            print(json.dumps(data,allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-begin,1))
    save("summary.json",dict(inputs=ids,model=model,panel=ids[0],n=len(jobs),part=part,sources=src,
                            seed=SEED,tokens=rd.ids,cap=8,arms=ARMS,calls=rd.calls,checks=rd.checks,
                            peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()

"""R108. Four towers sharing the same visual payload, two real LM readouts each."""
from __future__ import annotations
from itertools import product
import torch

from control import append, digest
import geometry_tower as gt
from geometry_verify import ARMS, validate, name
from mosaic_worker import answer, capture
from frontend import Host
from runio import Shard, rgb, rows, sha_tensor


def evaluate(host,image,audit):
    batch=gt.inputs(host,image,check=audit)
    px=sha_tensor(batch.pixels)
    out=[]
    checks={}
    for w,r in product(range(2),repeat=2):
        with capture(host.vi,audit) as counts:
            visual,tower=gt.tower(host,batch,w,r,check=audit)
        assert tower["pixels_sha"]==px
        if audit:
            assert counts==[576]*34+[144]
            checks[f"{w}{r}"]=dict(physical=counts,hashes=tower.pop("audit"))
            gt.check_pair(host,batch,visual)
        for l in (0,1):
            arm=name(w,r,l)
            p,keep=gt.prompt(host,batch,visual,l,check=audit)
            if audit and w==r==l:
                gt.check_diagonal(host,image,w,p,keep)
            active=p.query if keep is None else p.query.index_select(0,keep)
            assert torch.equal(active,visual)
            read=answer(host,p,keep,audit)
            assert read["k"]==144
            out.append(dict(arm=arm,action=arm,readout_arm=arm,branch="single",x=None,steps=0,
                       selected=[],order=[],hit=None,defect=None,coverage=None,lm_rows=181,calls=1,refs=0,
                       active_sha=tower["active_sha"],tower=tower,l=l,**read))
    assert [u["arm"] for u in out]==ARMS and sha_tensor(batch.pixels)==px
    return out,checks


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    validate(cfg)
    host=Host()
    audit=cfg["audit"]
    data=rows(cfg["samples"])[ex.i::ex.n]
    log=ex.w/"predictions.jsonl"
    files=[log]
    if audit:
        files.append(ex.w/"controls.jsonl")
    for i,s in enumerate(data):
        with rgb(s) as image:
            predictions,extra=evaluate(host,image,audit)
        for rec in predictions:
            append(log,dict(id=s["id"],role=s["role"],sha256=s["sha256"],**rec))
        if audit:
            append(files[-1],dict(id=s["id"],checks=extra))
        if i==0 or (i+1)%10==0 or i+1==len(data):
            ex.progress(rows=i+1,total=len(data),peak=torch.cuda.max_memory_allocated(),id=s["id"])
    ex.finish(files,arms=ARMS,images=len(data),rows=8*len(data),id_hash=digest([s["id"] for s in data]),
              audit=audit,towers=4*len(data),extra_towers=2*len(data)*int(audit))


if __name__=="__main__":
    main()

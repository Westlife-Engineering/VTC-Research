"""OS01. Evaluate both local exchanges and whole-budget candidate partitions with an aligned readout."""
import json
import time
from semanticbudget.assets import Clip,STYLES,digest,ENV
import torch
import numpy as np

from common import OUT,expired,save,sha
from handbook.panel import CHAPTERS,retrieve
from scorecard import parents,read
from semanticbudget.groups import counts
from semanticbudget.layout import SEED,TRIALS,N,MASKS,ALL,plan


def work(e,r,validate):
    im,pix,x,native = e.picture(r)
    i = list(CHAPTERS).index(r["category"])
    rng = int(sha((r["ticket"]+str(SEED)).encode())[:10],16)%N
    w = e.last.mix(TRIALS)
    # Candidate text is fixed per product; compare first and second entry without reading the item code.
    scores = (w@e.delta.flatten(0,1).T).view(-1,3,8)
    drift = torch.linalg.vector_norm(w-w[1],dim=-1)
    drift[75:] = torch.linalg.vector_norm(w[75:]-w[0],dim=-1)
    coarse,medium,fine = e.last.raw
    # The group order within a 4x4 is raster. Rebuild 2x2 tile ownership explicitly.
    rep = medium.view(36,2,2,-1).repeat_interleave(2,1).repeat_interleave(2,2).reshape_as(fine)
    delta = fine-rep
    spread = torch.stack((delta.square().sum((1,2)),4*(medium-coarse).square().sum((1,2))))
    maps = plan(scores.cpu().numpy(),drift.cpu().numpy(),spread.cpu().numpy(),i,rng)
    assert [counts(level) for level in maps]==[576,144,36]+[144]*(len(ALL)-3)
    feats = e.last.mix(maps)
    measured = (feats@e.delta.flatten(0,1).T).view(-1,3,8)
    close = torch.linalg.vector_norm(feats-feats[0],dim=-1)
    assert torch.allclose(scores[:3],measured[:3],atol=1e-6,rtol=1e-5)
    part = scores[:75,2,i].cpu().numpy()
    change = np.stack([part[39:75]-part[1],np.zeros(36),part[3:39]-part[1]],1)
    estimated = part[1]+change[np.arange(36),maps].sum(1)
    check = []
    if validate:
        for method in ("semantic","scatter","replay","amplify"):
            j = ALL.index(method)
            split = e.last.direct(x,maps[j])
            err = (feats[j]-split).abs()
            check.append(dict(arm=method,error=float(err.max())))
            assert check[-1]["error"]<2e-5
    return dict(ticket=r["ticket"],digest=r["sha256"],category=r["category"],split=r["split"],
       image=sha(im.tobytes()),pixels=digest(pix),features=digest(x[1:]),half_native=(native@e.delta[:,i].T).tolist(),
       gap=measured[:,:,i].tolist(),layouts=maps.tolist(),additive=estimated.tolist(),rep_error=close.tolist(),
       trials=scores[:,:,i].tolist(),drift=drift.tolist(),random=rng,checks=check)


@torch.inference_mode()
def main():
    ids = parents()
    h = read(ids[2])
    q,_,_ = retrieve(ids[0])
    e = Clip(ids[1])
    assert h["inputs"][:2]==ids[:2] and h["freeze"]==e.freeze and h["maxerr"]<2e-5
    assert h["text"]==e.text_hash and h["prompts"]==e.prompts_hash and h["length"]==e.length
    checked = set()
    start = time.monotonic()
    with (OUT/"routes.jsonl").open("x") as f:
        for i,g in enumerate(q):
            expired()
            v = work(e,g,g["category"] not in checked)
            checked.add(g["category"])
            print(json.dumps(v,separators=(",",":"),allow_nan=False),file=f,flush=True)
            if i%12==11:
                print(i+1,len(q),round(time.monotonic()-start,2))
    save("summary.json",dict(inputs=ids,n=len(q),methods=ALL,styles=STYLES,seed=SEED,candidates=sha(MASKS.tobytes()),
              count=N,text=e.text_hash,env=ENV,freeze=e.freeze,peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()

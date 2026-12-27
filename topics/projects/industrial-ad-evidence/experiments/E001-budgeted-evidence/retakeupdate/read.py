"""RE01. Frozen, shared 49-row layouts. Separate system references for pixels and two views."""
import json
import time
import torch

from batchcode.design import base, restore
from common import OUT, expired, save, sha
from engine import tensor_hash
from fruitqa.read import setup, templates
from multitask.regions import cells
from pairingqa.run_pair import check, compress, decode, render
from reallocateqa.measure import pooling
from retake.partial import WORDS
from retakeupdate.panel import OO, SLOTS, Y, combine, frame, load
from scorecard import parents, read

ARMS = ("L", "M", "U", "K", "P", "B")


def prompts(pair):
    stem = "The white label carries a three-digit code. A gray patch can hide any digit. "
    if pair:
        stem += ("The photos are in time order. For each digit use the second photo if visible there, "
                 "otherwise the first photo. If both show it, the second overrides the first. "
                 "Use ? for a digit hidden in both photos. ")
    else:
        stem += "Use ? for a digit that is hidden. "
    qs = [stem+"Read the code from left to right. Write only the three characters."]
    return qs+[stem+f"Read only the {side} digit of the code. Write just one character."
               for side in ("leftmost", "middle", "rightmost")]


def turns(ims, body, mapping):
    content = [dict(type="image", image=x) for x in ims]+[dict(type="text", text=body)]
    return [dict(role="user", content=content)]


def layout():
    coarse = [[2,3,9,10], [38,39,45,46]]
    fine = [23,24]
    others = sorted(set(range(49))-set(sum(coarse, []))-set(fine))
    pieces = sorted([cells(g) for g in coarse]+[cells([i]) for i in others]
                    +[[k] for k in cells(fine)])
    assert len(pieces)==49 and sorted(sum(pieces, []))==list(range(196))
    return [(u,u) for u in pieces], [pieces.index([14*Y+i]) for i in SLOTS]


def update(x, y, slots, hidden, shared):
    # x is the old 49-row state. y is the current observation. No code values used.
    assert x.shape==y.shape and len(x)==49
    new = y.clone()
    new[slots[hidden]] = x[slots[hidden]]
    stale = new.clone()
    stale[slots[shared]] = x[slots[shared]]
    return dict(L=y, M=((x.float()+y.float())/2).half(), U=new, K=stale)


@torch.inference_mode()
def main():
    ids = parents()
    data = load(ids[0])
    rgbs = {r["id"]:base(r) for r, _ in restore(read(OO)["inputs"][0])}
    e, rd = setup("3B", ids, WORDS)
    spans, slots = layout()
    ix = torch.tensor([s[0] for s,_ in spans], device=e.device)
    signatures, audit, cache = {}, [], {}
    start = time.monotonic()

    def observe(im, key):
        assert sha(im.tobytes())==key
        p = e.prepare(im,392)
        assert torch.isfinite(p["visual"]).all()
        (v, _), coord, area = pooling(p["visual"], spans)
        assert torch.equal(coord,ix) and (area[slots]==1).all()
        sig = dict(native=tensor_hash(p["visual"]), content=tensor_hash(v), pixels=tensor_hash(p["pixels"]))
        assert sig==signatures.setdefault(key, sig)
        return dict(use=(v,ix), im=im, grid=p["grid"], pixels=p["pixels"], side=392, prefix=p["prefix"], n=196)

    with (OUT/"pred.jsonl").open("x") as f:
        for i, g in enumerate(data):
            expired()
            x, y = [observe(frame(rgbs[g["id"]], g["face"], w, h), key)
                    for w,h,key in zip(g["words"],g["masks"],g["images"][:2],strict=True)]
            if not i:
                single = templates(e,x,x["im"],prompts(False),True,WORDS,True)
                double = [render(e,[x,y],q,make_turns=turns) for q in prompts(True)]
                meta = dict(single=[(u["template"], u["text"]) for u in single],
                            double=[(u["text_hash"], u["text"]) for u in double])
            hidden = g["masks"][1]
            views = update(x["use"][0],y["use"][0],slots,hidden,g["role"][2])
            views["P"] = observe(combine(x["im"],y["im"],hidden),g["images"][2])["use"][0]
            views["B"] = torch.cat([x["use"][0],y["use"][0]])
            arms = {}
            for name,v in views.items():
                assert len(v)==(98 if name=="B" else 49)
                digest = tensor_hash(v)
                if digest not in cache:
                    if name=="B":
                        batch = [compress(t,[x,y],"use") for t in double]
                        assert all(b["text"]==98+t["text"] for t,b in zip(double,batch,strict=True))
                        outputs = decode(rd,batch)
                        if not i:
                            audit = [check(e,rd,t,b,a,False)
                                     for t,b,a in zip(double,batch,outputs,strict=True)]
                    else:
                        outputs = rd.run(x,single,v,ix,name,(0,1) if not i else (),cap=8)
                    cache[digest] = outputs
                arms[name] = dict(digest=digest, answers=cache[digest])
            print(json.dumps(dict(case=g, arms=arms),separators=(",",":"),allow_nan=False),file=f,flush=True)
            if (i+1)%10==0:
                print(i+1,rd.calls,round(time.monotonic()-start,1))
    assert rd.calls==len(cache) and len(signatures)==84
    save("summary.json",dict(inputs=ids, model="3B", lock=e.lock, arms=ARMS, n=len(data),
            positions=ix.tolist(), slots=slots, images=signatures, checks=rd.checks, pair_checks=audit,
            words=WORDS,tokens=rd.ids,cap=8,prompts=[prompts(False),prompts(True)],templates=meta,
            calls=rd.calls,peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()

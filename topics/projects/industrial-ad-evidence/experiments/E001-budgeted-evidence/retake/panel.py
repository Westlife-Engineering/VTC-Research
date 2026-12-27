"""OO00. Missing digits and identifiable decisions on NK images, prior to any model invocation."""
from collections import Counter
from itertools import product
import json

import numpy as np
from PIL import Image

from batchcode.design import restore,synth,base,plate,PAIRS,SIDES
from common import OUT,expired,save,sha,parent_file,read_jsonl
from scorecard import read,table,parents

CONDITIONS = ("clear","key_left","key_right","other_left","other_right","near_left","near_right")
LEVEL = 24
BLOCK = (112,112,112)


def state(slot,cond):
    if cond=="clear":
        return "clear",-1,-1
    mode,which = cond.split("_")
    assert cond in CONDITIONS and 0<=slot<3
    return mode,SIDES.index(which),(slot+int(mode=="other"))%3


def rectangle(xy,digit,near):
    x,y = xy
    x = 28*x+15*(digit-1)
    y = 28*y-36*int(near)
    return (x-8,y-12,x+8,y+12)


def covered(im,desc,cond):
    out = im.copy()
    mode,j,k = state(desc["slot"],cond)
    if j>=0:
        out.paste(BLOCK,rectangle(desc["xy"][j],k,mode=="near"))
    return out


def possible(codes,j,k):
    assert len(codes)==2 and all(len(s)==3 and s.isdigit() for s in codes)
    if j<0:
        return [codes]
    assert j in (0,1) and k in range(3)
    result = []
    for digit in "0123456789":
        pair = list(codes)
        pair[j] = pair[j][:k]+digit+pair[j][k+1:]
        result.append(pair)
    return result


def decisions(options):
    def need(seq):
        v = set(seq)
        return next(iter(v)) if len(v)==1 else "R"
    return dict(left=need(x[0] for x in options),right=need(x[1] for x in options),
                compare=need("Same" if u==v else "Different" for u,v in options))


def record(d,entry,cond):
    mode,j,k = state(d["slot"],cond)
    orig = entry["goals"]["both"].split()
    options = possible(orig,j if mode in ("key","other") else -1,k)
    expected = decisions(options)
    assert len({tuple(x) for x in options})==len(options)
    assert (expected["compare"]=="R")==(
        mode=="key" or (mode=="other" and orig[0]==orig[1]))
    assert sum(t=="R" for t in expected.values())==int(len(options)>1)+int(expected["compare"]=="R")
    return dict(product=d["product"],origin=entry["image"],selection=entry["selection"],codes=orig,cell=d["slot"],
                mode=mode,side=j,digit=k,condition=cond,alternatives=len(options),target=expected)


def render(rgb,d,g):
    raw = synth(rgb,d,LEVEL,g["selection"])
    assert sha(raw.tobytes())==g["origin"]
    return covered(raw,d,g["condition"])


def inspect(im,d,g):
    """All ten legal values produce the exact same 392-square RGB after occlusion."""
    c,j,k = g["condition"],g["side"],g["digit"]
    if j<0:
        return
    x,y = d["xy"][j]
    mask = rectangle((x,y),k,g["mode"]=="near")
    assert im.crop(mask).getextrema()==tuple((v,v) for v in BLOCK)
    for i,(a,b) in enumerate(d["xy"]):
        rect = (a*28-28,b*28-16,a*28+28,b*28+16)
        region = im.crop(rect)
        ref = plate(g["codes"][i],LEVEL,d["faces"][i])
        if i!=j or g["mode"]=="near":
            assert region.tobytes()==ref.tobytes()
            continue
        local = tuple(z-rect[h%2] for h,z in enumerate(mask))
        for opt in possible(g["codes"],j,k):
            new = plate(opt[i],LEVEL,d["faces"][i])
            new.paste(BLOCK,local)
            assert new.tobytes()==region.tobytes()
        # No damage to the ink of either visible digit for these printed codes.
        back = np.asarray(ref)
        a0,b0,a1,b1 = local
        for l in range(3):
            if l!=k:
                choices = [np.asarray(plate(o[i],LEVEL,d["faces"][i]))
                            for o in possible(g["codes"],j,l)]
                delta = np.any(np.stack(choices)!=back,axis=(0,3))
                assert not delta[b0:b1,a0:a1].any()


def assemble(uid,audit=False):
    out = []
    for r,d in restore(uid):
        expired()
        x = base(r)
        for entry in d["entries"]:
            if entry["size"]!=LEVEL:
                continue
            for cond in CONDITIONS:
                g = record(d,entry,cond)
                im = render(x,d,g)
                if audit:
                    inspect(im,d,g)
                out.append(dict(**g,digest=sha(im.tobytes())))
    groups = {}
    for g in out:
        groups.setdefault(g["digest"],[]).append(g)
    assert len(out)==168 and len(groups)==144
    for items in groups.values():
        z = items[0]
        assert len(items)==(2 if z["mode"]=="key" else 1)
        assert all(g["condition"]==z["condition"] and g["target"]==z["target"] for g in items)
        if len(items)==2:
            assert items[0]["codes"]!=items[1]["codes"]
            assert {a==b for a,b in (u["codes"] for u in items)}=={True,False}
    return out


def load(uid):
    h = read(uid)
    p = parent_file(uid,"occlusion.jsonl")
    assert h["sha"]==sha(p.read_bytes()) and h["level"]==LEVEL and h["conditions"]==list(CONDITIONS)
    data = read_jsonl(p)
    assert data==assemble(h["inputs"][0])
    return data


def main():
    ids = parents()
    data = assemble(ids[0],True)
    p = OUT/"occlusion.jsonl"
    with p.open("x") as f:
        for g in data:
            print(json.dumps(g,separators=(",",":"),allow_nan=False),file=f)
    rows = []
    for c in CONDITIONS:
        sub = [g for g in data if g["condition"]==c]
        unique = len({g["digest"] for g in sub})
        counts = {k:sum(g["target"][k]=="R" for g in sub) for k in sub[0]["target"]}
        rows.append(dict(condition=c,edits=len(sub),unique=unique,**counts,
            same=sum(g["target"]["compare"]=="Same" for g in sub),
            different=sum(g["target"]["compare"]=="Different" for g in sub)))
    table("scope.csv",rows)
    save("summary.json",dict(inputs=ids,sha=sha(p.read_bytes()),level=LEVEL,n=len(data),
                        unique=sum(r["unique"] for r in rows),conditions=CONDITIONS,block=BLOCK))


if __name__=="__main__":
    main()

"""PE01b. Same-axis prompts from OF, no true-side information in generation."""
import json
import sys
import time
import numpy as np
import torch

from amend.design import LETTERS,questions
from amend.panel import SETS
from amend.read import CAP
from attentionqa.mass import representation
from common import OUT,expired,save,sha
from engine import tensor_hash
from fruitqa.read import setup,templates
from multitask.precision import recover
from normalside.panel import base
from normalside.edits import pair_set
from scorecard import parents,read


def prompts(axis):
    return {c:{k:v for k,v in questions(c).items() if k.startswith("where")}
            for c,s in SETS.items() if s[0]==axis}


def unpack(e,p):
    proc = e.processor.image_processor
    pixels = p["pixels"].cpu().float().numpy().reshape(14,14,2,2,3,2,14,14)
    assert np.array_equal(pixels[:,:,:,:,:,0],pixels[:,:,:,:,:,1])
    arr = pixels[:,:,:,:,:,0].transpose(0,2,5,1,3,6,4).reshape(392,392,3)
    rgb = (arr*np.array(proc.image_std)+np.array(proc.image_mean))/proc.rescale_factor
    err = float(np.abs(rgb-rgb.round()).max())
    assert err<.25 and rgb.round().min()>=0 and rgb.round().max()<=255
    return rgb.round().astype(np.uint8),err


@torch.inference_mode()
def main():
    axis, = sys.argv[1:]
    ids = parents()
    data = read(ids[0])
    rows = read(data["inputs"][0])["rows"]
    exp = [t for t in data["records"] if t["axis"]==axis]
    qs = prompts(axis)
    listq = [x for q in qs.values() for x in q.values()]
    assert len(listq)==6
    e,rd = setup("3B",ids,tuple(LETTERS))
    start = time.monotonic()
    n = 0
    with (OUT/"trace.jsonl").open("x") as f:
        for i,r in enumerate(rows):
            if r["source"] not in qs:
                continue
            im = base(r)
            assert sha(im.tobytes())==r["resized"]
            for edited,m in pair_set(im,axis):
                expired()
                assert exp[n]==dict(i=i,source=r["source"],**m)
                p = e.prepare(edited,392,taps=(16,),prompt=listq[0])
                recovered = recover(e,p)
                pixels,err = unpack(e,p)
                assert np.array_equal(pixels,np.asarray(edited))
                ts = templates(e,p,edited,listq,True,LETTERS,not n)
                record = dict(edit=exp[n],rgb=sha(pixels.tobytes()),round_error=err,repair=recovered,
                    templates=[t["template"] for t in ts],pixels=tensor_hash(p["pixels"]),arms={})
                for arm in ("full","mean"):
                    v,ix = representation(p["visual"],arm)
                    name = "recovered" if arm=="full" and recovered else arm
                    check = (0,1,5) if not n else ()
                    ans = rd.run(p,ts,v,ix,name,check,CAP)
                    record["arms"][arm] = dict(ids=ix.tolist(),visual=tensor_hash(v),
                        by={c:dict(zip(q,ans[2*j:2*j+2],strict=True)) for j,(c,q) in enumerate(qs.items())})
                print(json.dumps(record,separators=(",",":"),allow_nan=False),file=f,flush=True)
                n += 1
            print(n,len(exp),round(time.monotonic()-start,2))
    assert n==len(exp)==96 and rd.calls==2*n
    save("summary.json",dict(inputs=ids,model="3B",n=n,axis=axis,questions=qs,tokens=rd.ids,
        cap=CAP,checks=rd.checks,calls=rd.calls,peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()

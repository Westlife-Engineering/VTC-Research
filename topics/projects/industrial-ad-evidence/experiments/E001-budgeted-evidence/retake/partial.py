"""OO02. Keep the visible portion of a code, or explicitly ask which slot a new photo must recover."""
import json
import sys
import time
import torch

from batchcode.design import SIDES
from batchcode.read import formats
from common import expired,save,OUT,parent_file,read_jsonl
from engine import tensor_hash
from fruitqa.read import setup,templates
from retake.read import elements,ARMS,CAP
from scorecard import parents,read

WORDS = (*"0123456789","?")
INTRO = ("Two white labels each carry a three-digit code. A gray patch may cover a digit. "
         "Any hidden digit could be 0 to 9. ")


def questions():
    out = {}
    fmt = "Use a question mark (?) for any digit that is hidden. "
    for t in SIDES:
        out[t] = INTRO+f"Read the {t} code. "+fmt+"Write only the three characters."
    out["joint"] = INTRO+"Read both codes. "+fmt+"Write three characters for the left code, a space, then three for the right."
    for t in SIDES:
        out["missing_"+t] = (INTRO+f"Which digit of the {t} code is covered? "
            "Answer 1 for the first, 2 for the middle, 3 for the last digit or 0 if no digit is covered. Write one number only.")
    return out


@torch.inference_mode()
def main():
    ids = parents()
    m = sys.argv[1]
    e,rd = setup(m,ids,WORDS)
    rid = ids[2 if m=="7B" else 1]
    h = read(rid)
    assert h["model"]==m and h["inputs"][0]==ids[0] and h["arms"]==list(ARMS)
    earlier = read_jsonl(parent_file(rid,"out.jsonl"))
    q = questions()
    ts = None
    start = time.monotonic()
    with (OUT/"partial.jsonl").open("x") as f:
        for i,((d,g,im,_),ref) in enumerate(zip(elements(ids[0],h["prev"]),earlier,strict=True)):
            expired()
            p = e.prepare(im,392)
            assert torch.isfinite(p["visual"]).all()
            assert ref["digest"]==g["digest"] and ref["pixel"]==tensor_hash(p["pixels"]) and ref["native"]==tensor_hash(p["visual"])
            if ts is None:
                ts = templates(e,p,im,list(q.values()),True,WORDS,True)
            row = dict(digest=g["digest"],pixel=ref["pixel"],native=ref["native"],arms={})
            for k,v,ix in formats(d["xy"],p["visual"]):
                if k not in ARMS:
                    continue
                assert tensor_hash(v)==ref["arms"][k]["content"] and ix.tolist()==ref["arms"][k]["positions"]
                verify = (0,2,4) if i in (0,1) else ()
                z = rd.run(p,ts,v,ix,k,verify,cap=CAP)
                row["arms"][k] = dict(content=tensor_hash(v),answers=dict(zip(q,z,strict=True)))
            print(json.dumps(row,separators=(",",":"),allow_nan=False,ensure_ascii=False),file=f,flush=True)
            if i%12==11:
                print(i+1,rd.calls,round(time.monotonic()-start,1))
    assert rd.calls==432
    save("summary.json",dict(inputs=ids,prior=rid,n=len(earlier),calls=rd.calls,model=m,arms=ARMS,checks=rd.checks,
            words=WORDS,tokens=rd.ids,cap=CAP,questions=q,keys=list(q),lengths=[t["text"] for t in ts],
            templates=[t["template"] for t in ts],peak=[torch.cuda.max_memory_allocated(i)
                                 for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()

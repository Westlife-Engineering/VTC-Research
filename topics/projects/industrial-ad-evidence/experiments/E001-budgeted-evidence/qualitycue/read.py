"""OZ. Greedy unrestricted three-digit replies, one independent prompt per row."""
import json
import sys
import torch

from batchcode.design import base,restore,synth
from batchcode.read import templates
from common import OUT,expired,save,sha
from engine import Engine,tensor_hash
from multitask.vqa import Answer
from qualitycue.layout import layouts,SIDES
from qualitycue.prompts import prompts
from scorecard import parents,read


def questions():
    return {str(i):f"Read the three-digit code on the {s} white label. Write just its three digits."
            for i,s in enumerate(SIDES)}


@torch.inference_mode()
def main():
    stage, = sys.argv[1:]
    assert stage in ("pilot","cue","swap")
    ids = parents()
    data = restore(ids[0])
    e = Engine()
    rd = Answer(e)
    rd.ids = [e.tokenizer.encode(w,add_special_tokens=False)[0] for w in "0123456789"]
    rd.letter = torch.tensor(rd.ids,device=rd.head)
    qs = questions() if stage=="pilot" else prompts()
    if stage=="cue":
        pilot = read(ids[1])
        assert pilot["stage"]=="pilot" and pilot["inputs"][0]==ids[0]
        assert pilot["stats"]["mean"][0] - pilot["stats"]["mean"][1] >= 4
    ts = None
    count = 0
    stats = {}
    with (OUT/"runs.jsonl").open("x") as f:
        for r,d in data:
            rgb = base(r)
            for t in d["entries"]:
                if t["size"]!=14 or (stage!="swap" and len(set(t["selection"]))==1):
                    continue
                expired()
                im = synth(rgb,d,t["size"],t["selection"])
                assert sha(im.tobytes())==t["image"]
                p = e.prepare(im,392,prompt=qs["0"])
                assert torch.isfinite(p["visual"]).all()
                if ts is None:
                    ts = templates(e,im,p,dict(questions=[dict(prompt=u) for u in qs.values()]))
                assert torch.equal(ts[0]["ids"],p["ids"]) and torch.equal(ts[0]["pos"],p["pos"])
                goals = [t["goals"][s] for s in SIDES]
                row = dict(id=d["id"],image=t["image"],goals=goals,visual=tensor_hash(p["visual"]),arms={})
                for a,(v,ix) in layouts(stage,d["xy"],p["visual"]).items():
                    check = (0,1) if stage=="pilot" else (0,6,14,20)
                    out = rd.run(p,ts,v,ix,a,check if not count else (),cap=8)
                    row["arms"][a] = dict(content=tensor_hash(v),selected=ix.tolist(),answers=dict(zip(qs,out,strict=True)))
                    for j,o in enumerate(out[:2]):
                        ok = o["raw"].strip()==goals[j] and o["stop"]=="eos"
                        key = a.rstrip("01")
                        axis = j if key==a else int(j!=int(a[-1]))
                        stats.setdefault(key,[0,0])[axis]+=ok
                print(json.dumps(row,separators=(",",":"),allow_nan=False),file=f,flush=True)
                count+=1
                print(count,stats,flush=True)
    assert count==(24 if stage=="swap" else 12)
    save("summary.json",dict(inputs=ids,stage=stage,n=count,cap=8,tokens=rd.ids,questions=qs,
                             checks=rd.checks,calls=rd.calls,stats=stats,text=[q["text"] for q in ts],
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()

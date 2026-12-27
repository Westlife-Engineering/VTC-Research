"""OX00/01. One fixed free-text question per product. No names of candidate defects."""
import json
import sys

import torch
from attentionqa.mass import representation
from common import OUT, expired, parent_file, read_jsonl, save
from engine import tensor_hash
from fruitqa.read import setup, templates
from handbook.panel import retrieve
from handbook.read import ARMS, LETTERS, process
from multitask.panel import rgb
from scorecard import parents, read

LIMIT = 40


def prompt(c):
    return (f"This {c} has a defect. Describe the visible appearance of the defect "
            "in one short English phrase. Give only the phrase.")


def answer(rd, p, t, v, ix, name, check=False):
    ans, = rd.run(p, [t], v, ix, name, (0,) if check else (), LIMIT)
    return dict(raw=ans["raw"], tokens=ans["tokens"], stop=ans["stop"], slots=len(ix),
                prompt=t["template"], text=t["text"], content=tensor_hash(v) if len(ix) else None)


@torch.inference_mode()
def main():
    phase, = sys.argv[1:]
    ids = parents()
    images, _, _ = retrieve(ids[0])
    rows = [r for r in images if r["split"] == phase]
    assert len(rows) == {"pilot":32, "rest":64}[phase]
    prev = {}
    for uid in ids[1:2 if phase=="pilot" else 3]:
        cfg = read(uid)
        assert cfg["model"]=="3B" and cfg["phase"]==phase and cfg["inputs"][0]==ids[0]
        for r in read_jsonl(parent_file(uid,"out.jsonl")):
            assert r["ticket"] not in prev
            prev[r["ticket"]] = r
    assert set(prev)=={x["ticket"] for x in rows}
    e, rd = setup("3B",ids,LETTERS)
    blind, native = {}, {}
    with (OUT/"notes.jsonl").open("x") as file:
        for i,r in enumerate(rows):
            expired()
            c = r["category"]
            old = prev[r["ticket"]]
            assert old["digest"]==r["sha256"] and c==old["category"]
            image = rgb(r)
            q = prompt(c)
            arms = {}
            for side, methods in ((392,ARMS[:2]),(196,ARMS[2:])):
                im,p = process(e,image,side)
                t, = templates(e,p,im,[q],True,LETTERS,c not in blind)
                for arm in methods:
                    v, ix = ((p["visual"],torch.arange(49,device=e.device)) if arm=="small"
                             else representation(p["visual"],arm))
                    assert tensor_hash(v)==old["arms"][arm]["content"] and ix.tolist()==old["arms"][arm]["coords"]
                    check = not p["repair"] and not any(x["name"]==arm for x in rd.checks)
                    a = answer(rd,p,t,v,ix,arm,check)
                    arms[arm] = a
                    if check and arm in ("full","small"):
                        y = e.model.generate(input_ids=t["ids"],attention_mask=t["mask"],pixel_values=p["pixels"],
                             image_grid_thw=p["grid"],max_new_tokens=LIMIT,repetition_penalty=1.,do_sample=False,use_cache=True)
                        native[arm] = y[0,t["ids"].shape[1]:].tolist()
                        assert native[arm]==a["tokens"]
            if c not in blind:
                b, = templates(e,p,im,[q],False,LETTERS,True)
                blind[c] = answer(rd,p,b,v[:0],ix[:0],"blind")
            print(json.dumps(dict(ticket=r["ticket"],digest=r["sha256"],arms=arms),allow_nan=False),file=file,flush=True)
            print(i+1,len(rows),rd.calls)
    assert len(blind)==8 and len(rd.checks)==3 and all(x["top_match"] for x in rd.checks)
    save("blind.json",blind)
    save("summary.json",dict(inputs=ids,phase=phase,cap=LIMIT,questions={c:prompt(c) for c in blind},
                            checks=rd.checks,native=native,n=len(rows),calls=rd.calls,peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()

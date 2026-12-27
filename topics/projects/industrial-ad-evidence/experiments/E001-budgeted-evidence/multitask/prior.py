"""MF03. Independent same-protocol answers with absent, constant or mismatched images."""
import json
import sys
from PIL import Image
import torch

from common import OUT, expired, save, sha
from contrast.language import Sharded
from engine import Engine, IMAGE_TOKEN, tensor_hash
from multitask.panel import panel, rgb
from multitask.precision import recover
from multitask.release import SOURCES
from multitask.vqa import Answer, template, turns
from scorecard import parents,read


def permutation(rows):
    # A bijection by image ID alone, sharing neither category source nor query.
    src = {s:sorted([r for r in rows if r["source"]==s],key=lambda r:sha(("MF03/"+r["id"]).encode()))
           for s in SOURCES}
    result = {}
    for i,name in enumerate(SOURCES):
        for r,g in zip(src[name],src[SOURCES[(i+1)%len(SOURCES)]],strict=True):
            assert r["source"]!=g["source"]
            result[r["id"]] = g
    assert len(result)==len({r["id"] for r in result.values()})==len(rows)
    return result


def bare(e,prompt):
    msgs = turns(None,prompt)
    msgs[0]["content"] = [block for block in msgs[0]["content"] if block["type"]!="image"]
    text = e.processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,add_vision_id=False)
    ids = e.tokenizer.encode(text,add_special_tokens=False)
    assert IMAGE_TOKEN not in ids and not {151652,151653}&set(ids)
    x = torch.tensor([ids],device=e.device)
    m = torch.ones_like(x)
    pos = e.model.get_rope_index(x,attention_mask=m)[0]
    assert torch.equal(pos,torch.arange(len(ids),device=e.device)[None,None].expand_as(pos))
    return dict(ids=x,mask=m,text=len(ids),pos=pos,bare=e.model.get_input_embeddings()(x),template=sha(text.encode()))


@torch.inference_mode()
def main():
    model,src = sys.argv[1:]
    assert model in {"3B","7B"}
    rows = panel(parents()[0])
    perm = permutation(rows)
    selected = [r for r in rows if str(SOURCES.index(r["source"])) in src]
    e = Engine() if model=="3B" else Sharded(read(parents()[1])["source"])
    rd = Answer(e)
    flat = e.prepare(Image.new("RGB",(392,392),(128,128,128)),392)
    ix = torch.arange(196,device=e.device)
    check,precision = [],[]
    with (OUT/"answers.jsonl").open("x") as f:
        for i,r in enumerate(selected):
            expired()
            alt = perm[r["id"]]
            im = rgb(alt).resize((392,392),Image.Resampling.BICUBIC)
            p = e.prepare(im,392,taps=(16,))
            fixed = recover(e,p)
            if fixed is not None:
                precision.append(dict(index=i,**fixed))
            assert torch.isfinite(p["visual"]).all()
            ts = [template(e,p,im,q["prompt"],i==0) for q in r["questions"]]
            raw = [bare(e,q["prompt"]) for q in r["questions"]]
            arms = dict(text=rd.run(p,raw,p["visual"][:0],ix[:0],"text"),
                        wrong=rd.run(p,ts,p["visual"],ix,"wrong",(0,) if not i else ()),
                        blank=rd.run(p,ts,flat["visual"],ix,"blank"))
            if not i:
                for j,t in enumerate(raw):
                    direct = e.model(input_ids=t["ids"],attention_mask=t["mask"],use_cache=False).logits[0,-1]
                    replay = e.model(inputs_embeds=t["bare"],attention_mask=t["mask"],
                                     position_ids=t["pos"],use_cache=False).logits[0,-1]
                    assert torch.equal(direct,replay)
                    check.append(dict(j=j,native=True,match=int(direct.argmax())==arms["text"][j]["tokens"][0],
                                      hash=tensor_hash(direct)))
            rec = dict(id=r["id"],altered=alt["sha256"],visual=tensor_hash(p["visual"]),template=[t["template"] for t in ts],
                       alt_text=[t["template"] for t in raw],questions=[q["id"] for q in r["questions"]],arms=arms)
            print(json.dumps(rec,separators=(",",":"),allow_nan=False),file=f,flush=True)
            if i%10==0:
                print(i,len(selected),r["source"])
    save("summary.json",dict(model=model,n=len(selected),input=parents(),panel=parents()[0],tokens=rd.ids,
                             checks=check,wrong=rd.checks,flat=tensor_hash(flat["visual"]),src=src,cap=8,
                             precision=precision,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()

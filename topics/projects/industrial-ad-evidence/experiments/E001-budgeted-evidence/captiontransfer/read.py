"""OX01. Frozen CLIP matches free descriptions to photographs, within one product only."""
from semanticbudget.assets import Clip, CLIPTokenizer, VISION, location, digest
import numpy as np
import torch
import torch.nn.functional as F

from captiontransfer.pairs import designs, margins, omit_name, summary
from common import expired, parent_file, read_jsonl, save
from handbook.panel import CHAPTERS, retrieve
from scorecard import parents, read, table

ARMS = ("full","mean","small")


def cost(rows,arm):
    return dict(arm=arm,n=len(rows),visual=sum(x["slots"] for _,x in rows),
                prefill=sum(x["slots"]+x["text"] for _,x in rows),
                generated=sum(len(x["tokens"]) for _,x in rows),
                eos=sum(x["stop"]=="eos" for _,x in rows),
                empty=sum(not x["raw"].strip() for _,x in rows),
                name_mentions=sum(omit_name(x["raw"],c)!=x["raw"].strip() for c,x in rows),
                unique_by_product=len({(c,x["raw"]) for c,x in rows}))


@torch.inference_mode()
def main():
    ids = parents()
    source,os,test = ids[:3]
    cfg = read(source)
    ref = read(os)
    oq,me = ref["inputs"]
    assert cfg["inputs"][0]==oq and read(test)["checks"]==3
    phase = cfg["phase"]
    m = {"pilot":2,"rest":4}[phase]
    data,labels,_ = retrieve(oq)
    notes = read_jsonl(parent_file(source,"notes.jsonl"))
    blind = read(source,"blind.json")
    cases = {c:[] for c in CHAPTERS}
    for d,l in zip(data,labels,strict=True):
        assert d["ticket"]==l["ticket"] and d["sha256"]==l["digest"]
        if d["split"]==phase:
            cases[d["category"]].append((l["kind"],l["rep"],d))
    assert [(d["ticket"],d["sha256"]) for d in data if d["split"]==phase]==[(r["ticket"],r["digest"]) for r in notes]
    by = {r["ticket"]:r["arms"] for r in notes}
    assert len(by)==len(notes)==m*16
    expenses = [cost([(d["category"],by[d["ticket"]][a]) for d in data if d["split"]==phase],a)
                for a in ARMS]+[cost(list(blind.items()),"blind")]
    table("cost.csv",expenses)
    e = Clip(me)
    assert e.text_hash==ref["text"] and e.prompts_hash==ref["prompts"]
    tok = CLIPTokenizer.from_pretrained(location(VISION),local_files_only=True)
    matrices,observations,items = {},{},[]
    sizes = []
    for idx,(c,batch) in enumerate(cases.items()):
        expired()
        ordered = sorted(batch)
        assert [v[0] for v in ordered]==[0]*m+[1]*m
        pics = [d for _,_,d in ordered]
        rows = [by[d["ticket"]] for d in pics]
        assert len({x[a]["prompt"] for a in ARMS for x in rows})==1
        vectors = torch.stack([e.picture(r)[-1] for r in pics])
        strings = {a:[x[a]["raw"].strip() for x in rows] for a in ARMS}
        strings.update({a+"_omit":[omit_name(t,c) for t in strings[a]] for a in ARMS})
        strings.update(blind=[blind[c]["raw"].strip()]*(2*m),fixed=["a photo of a "+c]*(2*m))
        vocab = sorted(set(t for v in strings.values() for t in v))
        words = tok(vocab,padding=True,return_tensors="pt").to("cuda")
        assert words.input_ids.shape[1]<=77
        sizes.extend(words.attention_mask.sum(1).tolist())
        encoded = F.normalize(e.model.get_text_features(**words).float(),dim=1)
        texts = {a:encoded[[vocab.index(t) for t in s]] for a,s in strings.items()}
        texts["manual"] = e.pair[2,idx].repeat_interleave(m,dim=0)
        texts["reverse"] = texts["manual"].flip(0)
        matrices[c] = dict(order=[r["ticket"] for r in pics],image_hash=digest(vectors),sim={})
        for a,t in texts.items():
            sim = (t.double()@vectors.double().T).cpu().numpy()
            matrices[c]["sim"][a] = sim.tolist()
            for design,d in designs(m).items():
                value = margins(sim,d)
                if a in ("fixed","blind") or (design=="within" and a in ("manual","reverse")):
                    assert not np.any(value[:,0])
                if a=="reverse":
                    assert np.array_equal(value[:,0],-observations[(design,"manual")][-1][:,0])
                observations.setdefault((design,a),[]).append(value)
                items.append(dict(product=c,design=design,arm=a,**summary(value,observations[(design,"full")][-1])))
    totals = []
    for (design,a),zs in observations.items():
        totals.append(dict(design=design,arm=a,**summary(np.concatenate(zs),np.concatenate(observations[(design,"full")]))))
    save("similarities.json",matrices)
    table("products.csv",items)
    table("total.csv",totals)
    save("summary.json",dict(inputs=ids,phase=phase,n=len(notes),text_hash=e.text_hash,model=VISION,
         unique_text_batches_by_product=len(sizes),max_clip_tokens=max(sizes),peak=torch.cuda.max_memory_allocated(),
         cost=expenses,totals=totals))


if __name__=="__main__":
    main()

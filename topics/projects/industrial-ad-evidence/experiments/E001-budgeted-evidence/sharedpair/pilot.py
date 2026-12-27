"""MD01. Two isolated native images, all four questions and both label orders."""
import time,json
import torch
from common import OUT,expired,save,sha,parent_file,product_rows,read_jsonl
from engine import IMAGE_TOKEN,tensor_hash
from roles.data import load_rgb
from scorecard import parents,read
from semanticpair.separate import Separate
from semanticpair.cards import card,pair,crop
from sharedpair.design import WORDS,CODES,templates,prompt,indices


class Model(Separate):
    question=staticmethod(prompt)
    alphabet={k:("Left","Right") for k in CODES}

    def cache_text(self,image,word,code,base):
        p=self.process(image,word,code)
        key=image.height,word,code
        assert torch.equal(p["pixel_values"],base["pixel_values"])
        ids=p["input_ids"]
        original=p["position_ids"]
        assert torch.equal(original,base["position_ids"])
        assert (base["input_ids"]!=ids).sum()==(2*(code=="m")+sum(a!=b for a,b in zip(WORDS[word].split(),WORDS["line"].split())))
        self.cache[key]=dict(input_ids=ids,position_ids=original,attention_mask=p["attention_mask"],
                              inputs_embeds=self.e.model.get_input_embeddings()(ids),use_cache=False)
        return p


def examples(prior):
    meta=read(prior)
    assert meta["two"] and meta["selection"]
    labels={r["product"]:r for r in meta["products"]}
    rows={r["id"]:r for p in labels for r in product_rows(p,"trainfit",("trainfit",))["trainfit"][:4]}
    assert len(rows)==24
    assert all(not v["label"] and v["official_pool"]=="train" for v in rows.values())
    seen=set()
    for evt in read_jsonl(parent_file(prior,"events.jsonl")):
        if (evt["side"],evt["k"],evt["order"])!=(224,6,1):
            continue
        p,i,j=evt["product"],evt["id"],evt["j"]
        assert i==labels[p]["train"][j] and i not in seen
        seen.add(i)
        patch=crop(load_rgb(rows[i]),evt["window"])
        assert sha(card(*pair(patch,patch,6,224),1).tobytes())==evt["hash"]
        x,pics=templates(patch,j)
        yield dict(id=i,product=p,j=j,window=evt["window"],sites=indices(j),base=sha(x.tobytes())),x,pics
    assert seen==set(rows)


@torch.inference_mode()
def main():
    prior=parents()[0]
    net=Model()
    start=time.monotonic()
    counts=native=0
    with (OUT/"events.jsonl").open("x") as out:
        for meta,x,pics in examples(prior):
            for (s,k),u in pics.items():
                expired()
                image=card(u,pics[-s,-k],1)
                obs,v=net.observe(image,tuple(WORDS),CODES)
                counts+=len(obs)
                native+=len(v)
                print(json.dumps(dict(**meta,s=s,k=k,rgb=sha(image.tobytes()),obs=obs,verified=v),allow_nan=False),file=out)
            out.flush()
            print(meta["product"],meta["j"],counts,round(time.monotonic()-start,2),flush=True)
    assert counts==24*4*8 and native==8
    save("summary.json",dict(inputs=parents(),forward=counts,native=native,labels=net.labels,
         prompts={w+"."+h:prompt(w,h) for w in WORDS for h in CODES},peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()

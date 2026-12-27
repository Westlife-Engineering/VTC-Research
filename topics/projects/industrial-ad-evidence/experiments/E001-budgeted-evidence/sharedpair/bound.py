"""MD03. Two questions draw exclusively from the same 16 coordinates per photograph."""
import torch
import numpy as np
import time,json,sys
from common import OUT,parent_file,read_jsonl,save,sha,expired
from scorecard import parents,read
from engine import IMAGE_TOKEN,tensor_hash
from semanticpair.cards import card
from sharedpair.design import WORDS,CODES
from sharedpair.pilot import Model,examples
from sharedpair.compress import encode
from sharedpair.layouts import EDGES

ARMS=("both","drop_other","drop_target","drop_edge","drop_corner","normal_other","first","second","average","swap")


def identify(u,v):
    d=u.astype(int)-v.astype(int)
    lum=np.abs(d.sum(-1))
    chroma=np.abs(d[...,0]-d[...,2])
    def pool(a):
        return a.reshape(8,28,8,28).sum((1,3)).reshape(-1)
    return [np.argsort(-pool(a),kind="stable")[:4].tolist() for a in (lum,chroma)]


def layout(sites,background,arm,word):
    i=int(word in ("red","blue"))
    target,other=sites[i],sites[1-i]
    excluded={"drop_other":other,"drop_target":target,"drop_edge":background[2:6],
              "drop_corner":background[:2]+background[6:]}.get(arm,[])
    ix=sorted(set(background+target+other)-set(excluded))
    affected=[i for i,r in enumerate(ix) if r in other]
    assert len(ix)==(12 if excluded else 16) and len(affected)==(0 if arm=="drop_other" else 4)
    return ix,affected


def intervene(z,clean,arm,ix,af):
    selected=z.reshape(2,64,-1)[:,ix,:].clone()
    if arm=="normal_other":
        selected[:,af]=clean.reshape(2,64,-1)[:,[ix[k] for k in af]]
    if arm in ("first","second","average","swap"):
        orig=selected[:,af].clone()
        if arm=="swap":
            selected[:,af]=orig.flip(0)
        else:
            x=orig.float().mean(0).half() if arm=="average" else orig[int(arm=="second")]
            selected[:,af]=x.unsqueeze(0)
            assert torch.equal(selected[0,af],selected[1,af])
    return selected.flatten(0,1)


def answer(net,z,clean,sites,background,arm):
    result={}
    for w in WORDS:
        ix,af=layout(sites,background,arm,w)
        rows=intervene(z,clean,arm,ix,af)
        for code in CODES:
            p=net.cache[224,w,code]
            visual=p["input_ids"][0]==IMAGE_TOKEN
            index=torch.nonzero(visual).flatten()
            keep=~visual
            keep[index[ix]]=True
            keep[index[[i+64 for i in ix]]]=True
            take=torch.nonzero(keep).flatten()
            emb=p["inputs_embeds"][:,take].clone()
            emb[0,visual[take]]=rows
            pos=p["position_ids"][:,:,take]
            assert torch.equal(pos[:,:,~visual[take]],p["position_ids"][:,:,~visual])
            logits=net.e.model(inputs_embeds=emb,position_ids=pos,attention_mask=p["attention_mask"][:,take],
                               use_cache=False).logits[0,-1]
            result[w+"."+code]=net.measure(logits,code)
    return result


@torch.inference_mode()
def main():
    prior,old,report=parents()[:3]
    shard=read(old)["shard"]
    assert old==read(report)["inputs"][1+shard]
    baseline={(v["id"],v["s"],v["k"]):v for v in read_jsonl(parent_file(old,"events.jsonl"))}
    model=Model()
    count=0
    begin=time.monotonic()
    with (OUT/"events.jsonl").open("x") as f:
        for meta,x,pics in examples(prior):
            if (meta["id"],1,1) not in baseline:
                continue
            clean=encode(model,card(x,x,1))
            for (s,k),u in pics.items():
                ref=baseline.pop((meta["id"],s,k))
                v=pics[-s,-k]
                img=card(u,v,1)
                assert ref["rgb"]==sha(img.tobytes())
                if count==0:
                    _,native=model.observe(img,tuple(WORDS),CODES)
                else:
                    native=[]
                z=encode(model,img)
                assert tensor_hash(z)==ref["visual"] and tensor_hash(clean)==ref["normal"]
                sites=identify(u,v)
                assert all(set(a)==set(b) for a,b in zip(sites,meta["sites"]))
                assert sorted(EDGES+sites[0]+sites[1])==ref["layouts"]["both"]["row"]
                arms={}
                for name in ARMS:
                    expired()
                    arms[name]=answer(model,z,clean,sites,EDGES,name)
                    count+=len(arms[name])
                assert arms["both"]==ref["arms"]["both"]
                print(json.dumps(dict(**meta,s=s,k=k,rgb=ref["rgb"],picked=sites,arms=arms,
                                    verified=native),allow_nan=False),file=f)
                f.flush()
            print(shard,meta["product"],meta["j"],count,round(time.monotonic()-begin,2),flush=True)
    assert count==3840 and not baseline
    save("summary.json",dict(inputs=parents(),shard=shard,queries=count,labels=model.labels,
                             arms=ARMS,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()

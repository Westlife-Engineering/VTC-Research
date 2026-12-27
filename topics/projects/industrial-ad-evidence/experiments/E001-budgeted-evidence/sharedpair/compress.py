"""Re-read the same native visual sequence after a fixed-content or matched-budget intervention."""
import time,sys,json
import torch
from common import OUT,expired,save,sha,parent_file,read_jsonl
from engine import IMAGE_TOKEN,tensor_hash
from scorecard import parents,read
from semanticpair.cards import card
from sharedpair.design import WORDS,CODES
from sharedpair.pilot import Model,examples
from sharedpair.layouts import options


def encode(net,image):
    p=net.process(image,"line","p")
    e=net.e
    z=e.vi(p["pixel_values"],grid_thw=p["image_grid_thw"])
    assert z.shape==(128,2048)
    return z


def decode(net,z,clean,cfg):
    device=z.device
    r=torch.as_tensor(cfg["row"],device=device)
    c=torch.as_tensor(cfg["position"],device=device)
    m=torch.as_tensor(cfg["normal"],device=device)
    i=torch.cat([r,64+r])
    normal=m.repeat(2)
    selected=z[i].clone()
    selected[normal]=clean[i[normal]]
    assert selected.shape==(32,2048)
    result={}
    for w in WORDS:
        for code in CODES:
            p=net.cache[224,w,code]
            ids=p["input_ids"][0]
            ix=torch.where(ids==IMAGE_TOKEN)[0]
            text=torch.where(ids!=IMAGE_TOKEN)[0]
            if not result:
                order=torch.sort(torch.cat([text,ix[i]])).values
                pick=ids[order]==IMAGE_TOKEN
                positions=order.clone()
                positions[pick]=ix[torch.cat([c,c+64])]
                assert torch.equal(order[~pick],text)
                assert torch.equal(order[pick],ix[i])
            emb=p["inputs_embeds"][:,order].clone()
            emb[0,pick]=selected
            pos=p["position_ids"][:,:,positions]
            assert torch.equal(pos[:,:,~pick],p["position_ids"][:,:,text])
            mask=p["attention_mask"][:,order]
            logits=net.e.model(inputs_embeds=emb,position_ids=pos,attention_mask=mask,use_cache=False).logits[0,-1]
            result[w+"."+code]=net.measure(logits,code)
    return result


@torch.inference_mode()
def main():
    shard=int(sys.argv[1])
    base,pilot,gate=parents()[:3]
    assert read(gate)["proceed"] and read(gate)["inputs"][0]==pilot
    frozen={(r["id"],r["s"],r["k"]):r for r in read_jsonl(parent_file(pilot,"events.jsonl"))}
    net=Model()
    n=checked=counter=0
    start=time.monotonic()
    with (OUT/"events.jsonl").open("x") as out:
        for idx,(meta,x,pics) in enumerate(examples(base)):
            if (idx//4+meta["j"])%2!=shard:
                continue
            clean=encode(net,card(x,x,1))
            for (s,k),u in pics.items():
                expired()
                v=pics[-s,-k]
                image=card(u,v,1)
                ref=frozen[meta["id"],s,k]
                assert ref["rgb"]==sha(image.tobytes()) and all(meta[key]==ref[key] for key in meta)
                baseline,verify=net.observe(image,tuple(WORDS),CODES)
                assert baseline==ref["obs"]
                checked+=len(baseline)
                z=encode(net,image)
                layouts=options(meta["sites"],u,v)
                arms={}
                for tag,cfg in layouts.items():
                    expired()
                    arms[tag]=decode(net,z,clean,cfg)
                    counter+=len(arms[tag])
                item=dict(**meta,s=s,k=k,arms=arms,visual=tensor_hash(z),rgb=ref["rgb"],
                          normal=tensor_hash(clean),layouts=layouts,native=verify)
                print(json.dumps(item,allow_nan=False),file=out)
                out.flush()
            n+=1
            print(shard,meta["product"],meta["j"],n,counter,round(time.monotonic()-start,2),flush=True)
    assert n==12 and checked==384 and counter==3840
    save("summary.json",dict(inputs=parents(),shard=shard,works=n,queries=counter,full=checked,
                             labels=net.labels,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                             methods=list(arms)))


if __name__=="__main__":
    main()

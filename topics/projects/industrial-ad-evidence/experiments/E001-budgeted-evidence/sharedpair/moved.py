"""MD03b, conditional. Reflect additive edits vertically, keep the underlying crop unchanged."""
import time,json
import torch
import numpy as np
from common import OUT,expired,save,sha,parent_file,read_jsonl
from scorecard import parents,read
from engine import tensor_hash
from sharedpair.pilot import Model,examples
from sharedpair.compress import encode
from sharedpair.design import WORDS,CODES
from semanticpair.cards import card
from sharedpair.bound import identify,answer
from sharedpair.layouts import EDGES

ARMS=("both","drop_other","drop_target","drop_edge","drop_corner","first","second","normal_other")


def flip(base,img):
    delta=img.astype(int)-base
    out=base+delta[::-1]
    assert out.min()>=0 and out.max()<=255
    return out.astype(np.uint8)


@torch.inference_mode()
def main():
    base,old,rep,checks=parents()[:4]
    assert old in read(rep)["inputs"][:2] and read(checks)["inputs"][0]==rep
    shard=read(old)["shard"]
    baseline={(v["id"],v["s"],v["k"]):v for v in read_jsonl(parent_file(old,"events.jsonl"))}
    model=Model()
    start=time.monotonic()
    count=0
    with (OUT/"events.jsonl").open("x") as out:
        for meta,x,pics in examples(base):
            if (meta["id"],1,1) not in baseline:
                continue
            old_sites=meta["sites"]
            meta["sites"]=[sorted(i^56 for i in site) for site in old_sites]
            clean=encode(model,card(x,x,1))
            for (s,k),u in pics.items():
                expired()
                ref=baseline.pop((meta["id"],s,k))
                v=pics[-s,-k]
                assert sha(card(u,v,1).tobytes())==ref["rgb"] and ref["sites"]==old_sites
                first,second=flip(x,u),flip(x,v)
                image=card(first,second,1)
                rgb=sha(image.tobytes())
                assert rgb!=ref["rgb"]
                sites=identify(first,second)
                assert [sorted(q) for q in sites]==meta["sites"]
                assert set(EDGES).isdisjoint(set(sum(sites,[])))
                full,native=model.observe(image,tuple(WORDS),CODES)
                z=encode(model,image)
                arms={"full":full}
                for name in ARMS:
                    expired()
                    arms[name]=answer(model,z,clean,sites,EDGES,name)
                count+=sum(len(r) for r in arms.values())
                print(json.dumps(dict(**meta,s=s,k=k,rgb=rgb,source=ref["rgb"],picked=sites,
                                 arms=arms,visual=tensor_hash(z),verified=native),allow_nan=False),file=out)
                out.flush()
            print(shard,meta["product"],meta["j"],count,round(time.monotonic()-start,1),flush=True)
    assert count==3456 and not baseline
    save("summary.json",dict(inputs=parents(),shard=shard,queries=count,labels=model.labels,
                             methods=list(arms),peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()

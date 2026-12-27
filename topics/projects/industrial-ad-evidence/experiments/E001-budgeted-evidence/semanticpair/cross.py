"""C11c. Native double images. Only same normal cards from the colour pilot."""
import json,sys,time
import torch
from common import OUT,expired,save,product_rows,read_jsonl,parent_file,sha
from roles.data import load_rgb
from scorecard import parents,read
from semanticpair.separate import Separate
from semanticpair.cards import COLOUR,TEMP,crop,pair,card
from semanticpair.listing import ALPHABETS,CONDITIONS,definitions,instruction


class Crossing(Separate):
    question = staticmethod(instruction)
    alphabet = {c:ALPHABETS[c.split(".")[0]] for c in CONDITIONS}

    def __init__(self):
        super().__init__()
        self.labels.update({v:self.token(v) for v in ("1","2")})

    def cache_text(self,image,word,code,base):
        native = super().cache_text(image,word,code,base)
        abc,head,listing = code.split(".")
        for compare in [(abc,"p",listing)] + ([(abc,head,"p")] if listing!="x" else []):
            other = ".".join(compare)
            prev = self.cache[image.height,word,other]
            assert torch.equal(native["position_ids"],prev["position_ids"])
            assert int((native["input_ids"]!=prev["input_ids"]).sum())==2*int(other!=code)
        return native

    def protocol(self,words=COLOUR,codes=CONDITIONS):
        return dict(labels=self.labels,temperatures=TEMP,questions=definitions(words,codes))


@torch.inference_mode()
def main():
    base = parents()[0]
    info = read(base)
    side,k = 224,6
    assert info["selection"] and info["two"]
    index = {r["id"]:r for cfg in info["products"]
             for r in product_rows(cfg["product"],"trainfit",("trainfit",))["trainfit"]
             if r["id"] in cfg["train"]}
    assert len(index)==24
    e = Crossing()
    rows = read_jsonl(parent_file(base,"events.jsonl"))
    count = checks = same = 0
    start = time.monotonic()
    with (OUT/"events.jsonl").open("x") as out:
        for r in rows:
            if r["side"]!=side or r["k"]!=k:
                continue
            expired()
            patch = crop(load_rgb(index[r["id"]]),r["window"])
            image = card(*pair(patch,patch,k,side),r["order"])
            assert sha(image.tobytes())==r["hash"]
            obs,verify = e.observe(image,COLOUR,CONDITIONS)
            for w in COLOUR:
                for old,new in (("AB","AB.p.p"),("BA","AB.m.p"),("LR","LR.p.p")):
                    assert r["obs"][w+"."+old]==obs[w+"."+new]
                    same += 1
            r.update(obs=obs,verified=verify)
            print(json.dumps(r,allow_nan=False),file=out)
            out.flush()
            checks += len(verify)
            count += len(obs)
            print(r["product"],r["j"],r["order"],count,round(time.monotonic()-start,1),flush=True)
    assert count==24*2*36 and checks==36 and same==48*6
    save("summary.json",dict(base=base,checks=checks,queries=count,identical=same,protocol=e.protocol(),
        peak_mib=torch.cuda.max_memory_allocated()/2**20,selection=True,two=True,
        scope="Repeat 24 training-only normals at 224/k6. Swap header and listing labels independently."))


if __name__=="__main__":
    main()

"""C12. Locked paired B1, original RGB to one host-visible coordinate set."""
import json
from PIL import Image
import numpy as np
import torch
from common import PRODUCTS,EXPAND,OUT,expired,save,sha,parent_file,read_jsonl,product_rows
from evidence.memory import build_bank,reference_distance,representation
from engine import tensor_hash
from roles.data import load_rgb
from scorecard import parents,read,table
from vision import prefix
from vision.grid import neighbors
from timing import observe,clock,stat
from semanticpair.choice import WORDS,CODES,candidates,primary_order,gaps,pick
from semanticpair.cards import crop,card,pair
from semanticpair.choose import ChoiceReader

P=PRODUCTS+EXPAND
BASE=("b16","b20.free","b20.top2")
LM=("defective.single","quality.single","defective.swap")
ARMS=BASE+LM


def getset(source):
    info = read(source)
    ids = {r["id"]:r for r in read_jsonl(parent_file(source,"predictions.jsonl"))}
    assert len(ids)==506 and info["checks"]==4
    data = []
    for p,h01 in zip(P,info["sources"],strict=True):
        split = "manifest" if p in PRODUCTS else "extension"
        rows = product_rows(p,split,roles=("dev",))["dev"]
        ordered = sorted(rows,key=lambda r:sha(("C12t/"+r["id"]).encode()))[:16]
        cfg = read(h01,"protocol.json")
        assert cfg["product"]==p and cfg["side"]==392 and len(ordered)==16
        loc = {x:i for i,x in enumerate(cfg["ids"])}
        d = np.load(parent_file(h01,"maps.npy"),allow_pickle=False)
        for r in ordered:
            uid = r["id"]
            tr = ids[uid]
            assert tr["product"]==p
            x = d[loc[uid],cfg["channels"].index("20.raw.eight")]
            w = candidates(x)
            data.append((p,uid,load_rgb(r),tr,w[0].tolist()))
    return sorted(data,key=lambda item:sha(("C12mix/"+item[1]).encode()))


class Request:
    def __init__(self,source):
        self.model = ChoiceReader()
        e = self.model.e
        self.far = neighbors(392,e.device)
        self.banks = {}
        self.setup = []
        for p,h01 in zip(P,read(source)["sources"],strict=True):
            refs = product_rows(p,"extra",("extra",))["extra"]
            info = read(h01,"protocol.json")
            assert info["references"]==[r["id"] for r in refs]
            torch.cuda.synchronize()
            start = clock()
            bank = build_bank(e,refs,392,layers=(16,20),rep=("raw",))
            torch.cuda.synchronize()
            ms = (clock()-start)/1.e6
            for dep in (16,20):
                assert tensor_hash(bank[dep,"raw"])==info["bank_sha"][str(dep)+".raw"]
            self.banks[p]=bank
            self.setup.append(dict(product=p,ms=ms,bytes=sum(x.numel()*x.element_size() for x in bank.values())))

    def __call__(self,p,uid,rgb,arm):
        small = rgb.resize((392,392),Image.Resampling.BICUBIC)
        state = prefix.start(self.model.e,small,392)
        def score(k):
            q = prefix.advance(self.model.e,state,k).raster()
            x = representation(q,"raw",14)
            mat = reference_distance(x,self.banks[p][k,"raw"],self.far)
            return mat.amin(0).amax(-1).cpu().numpy()
        if arm=="b20.free":
            return candidates(score(20))[0].tolist(),None,None
        win = candidates(score(16))
        if arm=="b16":
            return win[0].tolist(),None,None
        mid = clock()
        if arm=="b20.top2":
            v = gaps(score(20),win)["top2"]
        else:
            o = primary_order(uid)
            a,b = [crop(small,w.tolist()) for w in win]
            u,v0 = pair(a,b,None,224)
            def run(order,words):
                values,verify = self.model.observe(card(u,v0,order),words,(CODES[0],))
                return [order*values[w+"."+CODES[0]]["gap"] for w in words]
            if arm=="quality.single":
                d,n = run(o,WORDS)
                v = (d-n)/2
            else:
                v = run(o,WORDS[:1])[0]
                if arm=="defective.swap":
                    v = (v+run(-o,WORDS[:1])[0])/2
        return win[pick(v)].tolist(),v,mid


@torch.inference_mode()
def main():
    source = parents()[0]
    data = getset(source)
    assert len(data)==96
    start = clock()
    runner = Request(source)
    torch.cuda.synchronize()
    load_ms = (clock()-start)/1.e6
    save("schedule.json",dict(source=source,arms=ARMS,warmup=10,ids=[d[1] for d in data],
        setup=runner.setup,setup_ms=load_ms,b1=True,score="full sequence Qwen native",input="RGB memory",
        output="four cell indices; mid time includes synced CPU b16 heat and candidates"))
    seen = {}
    values = []
    with observe(),(OUT/"latency.jsonl").open("x") as f:
        for phase in ("warmup","forward","reverse"):
            for arm in ARMS[::-1] if phase=="reverse" else ARMS:
                expired()
                order = data[::-1] if phase=="reverse" else data[:10] if phase=="warmup" else data
                torch.cuda.reset_peak_memory_stats()
                elapsed = []
                extra = []
                for p,uid,rgb,truth,free in order:
                    torch.cuda.synchronize()
                    t0 = clock()
                    coordinate,value,mid = runner(p,uid,rgb,arm)
                    torch.cuda.synchronize()
                    t1 = clock()
                    if arm=="b20.free":
                        assert coordinate==free
                    elif arm=="b16":
                        assert coordinate==truth["win"][0]
                    else:
                        expected = truth["direct"]["20"]["top2"] if arm=="b20.top2" else truth["obs"][arm]
                        assert expected==value and coordinate==truth["win"][pick(expected)]
                    assert seen.setdefault((uid,arm),(coordinate,value))==(coordinate,value)
                    ms = (t1-t0)/1.e6
                    delta = None if mid is None else (t1-mid)/1.e6
                    elapsed.append(ms)
                    if mid is not None:
                        extra.append(delta)
                    row = dict(phase=phase,product=p,id=uid,arm=arm,value=value,output=coordinate,
                             ms=ms,add_ms=delta,full_images=1,crops=0 if arm in BASE else 4 if arm=="defective.swap" else 2,
                             reads=0 if arm in BASE else 1 if arm=="defective.single" else 2)
                    row.update(vision_images=1+row["crops"],raw_patches=784+row["crops"]*256,
                        prefix_depth=20 if arm.startswith("b20.") else 16,full_cells=196,
                        merged_to_lm=128*row["reads"],merged_created=64*row["crops"],refs=8,
                        prefix_queries=2 if arm=="b20.top2" else 1)
                    print(json.dumps(row,allow_nan=False),file=f)
                f.flush()
                if phase!="warmup":
                    mem = torch.cuda.max_memory_allocated()/2**20
                    for what,x in [("total",elapsed),("increment",extra)]:
                        if x:
                            values.append(dict(phase=phase,arm=arm,stage=what,peak_mib=mem,**stat(x)))
                    print(phase,arm,stat(elapsed),flush=True)
    table("times.csv",values)
    save("summary.json",dict(source=source,setup_ms=load_ms,n=len(data),arms=ARMS,
         formal=len(data)*len(ARMS)*2,checks=len(seen),same=True,times=values))
if __name__=="__main__":
    main()

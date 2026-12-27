"""I06. Complete E x L x G x R without sampling any more objects."""
from dataclasses import replace
from itertools import product
import torch
from common import expired,save
from evidence.verify import groups
from scorecard import parents,read
from firstblocks.run import Engine,SIDE,DEPTHS,evaluate
from firstblocks.score import load

ORIGINAL=dict(zip(("3333","7777","3777","7333","3377","7733","3337","7773"),
                  ("3","7","3.0","7.0","3.7","7.7","3.8","7.8"),strict=True))
UNIVERSE=tuple(map("".join,product("37",repeat=4)))
NEW=tuple(v for v in UNIVERSE if v not in ORIGINAL)
SENTINELS=("3777","7333")


class Factorial(Engine):
    arms=NEW+SENTINELS

    def forward(self):
        cache={}
        output=[]
        for key in self.arms:
            e,l,g,r=key
            if e not in cache:
                cache[e]=self.towers[e].state()
            if key[:2] not in cache:
                cache[key[:2]]=self.towers[l].advance(replace(cache[e]),7)
            if key[:3] not in cache:
                cache[key[:3]]=self.towers[g].advance(replace(cache[key[:2]]),8)
            a=replace(cache[key[:3]])
            for d in DEPTHS:
                output.append(self.towers[r].advance(a,d).raster())
        return torch.stack(output)


@torch.inference_mode()
def main():
    link,run=parents()
    cfg=read(run)
    products=cfg["products"]
    assert read(link)["index"][products[0]]==run and cfg["side"]==SIDE
    source=cfg["source"]
    engine=Factorial(source)
    details={}
    for p in products:
        expired()
        rows,h,g,ref=groups(p)
        a,b,_,data=load(run,p)
        assert a==rows and b==h and read(link)["index"][p]==run
        target={(k,d):data[d][ORIGINAL[k]] for k in SENTINELS for d in DEPTHS}
        details[p]=evaluate(engine,p,target,rows,h,ref)
    save("summary.json",dict(source=source,arms=engine.arms,side=SIDE,depths=DEPTHS,
                             first=run,link=link,original=ORIGINAL,sentinels=SENTINELS,
                             products=products,details=details,n=sum(v["n"] for v in details.values()),
                             max_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()

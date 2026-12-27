"""L05. Fixed-depth smaller inputs. References match the actual inference geometry."""
import argparse
import json
import torch
import numpy as np

from common import OUT,PRODUCTS,EXPAND,expired,save
from engine import Engine,tensor_hash
from evidence.memory import data
from kernels import packed
from roles.data import load_rgb
from scorecard import parents,read
from synth.blocked import BlockBank
import timing
from vision.grid import neighbors
from windows.check import bank_for
from windows.local import distance
from windows.runtime import Runner, dispatch

SIZES=(560,616,644)
ARMS=[f"fixed.23@{s}" for s in SIZES]+["fixed.23@672","heat.4.23.mix@672","heat.9.23.mix@672"]


class Edge:
    def __init__(self,refs,side):
        width=side//28
        self.size=width
        self.padded=(width+3)//4*4
        axis=torch.arange(self.padded,device=refs.device).clamp(max=width-1)
        self.idx=(axis[:,None]*width+axis[None]).flatten()
        self.block=BlockBank(refs.index_select(1,self.idx),tile=4)

    def __call__(self,x):
        score=self.block(x.index_select(0,self.idx))
        return score.view(self.padded,self.padded)[:self.size,:self.size].reshape(-1)


def topn(side):
    return round((side//28)**2/100)


class Compare(Runner):
    def prepare(self,arms):
        for p in PRODUCTS:
            refs,_=data(p)
            for s in SIZES:
                values=bank_for(self.e,refs,s,(23,))[23]
                self.bank[p,s,23]=Edge(values,s)
                del values
            # Only retain the two layers used at 672 for this comparison.
            from windows.runtime import block_bank
            for k,b in bank_for(self.e,refs,672,(16,23)).items():
                self.bank[p,672,k]=block_bank(b)
            del b

    def __call__(self,arm,p,image,cuts):
        side=int(arm.split("@")[1])
        if side==672:
            return super().__call__(arm,p,image,cuts)
        st=packed.start(self.e,image,side)
        packed.advance(self.e,st,23)
        z=self.bank[p,side,23](st.raster())
        k=topn(side)
        return dict(score=float(z.topk(k).values.double().mean()),n=len(z),k=0,side=side,
                    ratio=0,vision_depth=23,patch_blocks=23*(side//14)**2,top=k,references=8,lookups=1,lm_depth=0)


@torch.inference_mode()
def quality(side,product,precheck=False):
    e=Engine()
    refs,rows=data(product)
    if precheck:
        ids={r["id"] for offset in (0,4) for r in timing.examples(4,offset)}
        rows=[r for r in rows if r["id"] in ids]
        assert len(rows)==16
    protocols=[]
    for s in (SIZES if precheck else (side,)):
        ref=bank_for(e,refs,s,(23,))[23]
        bank=Edge(ref,s)
        far=neighbors(s,e.device)
        maps=[]
        raw=[]
        for j,row in enumerate(rows):
            expired()
            st=packed.start(e,load_rgb(row),s,check=j==0)
            packed.advance(e,st,23)
            z=st.raster()
            x=bank(z)
            control=distance(z,ref,far)
            assert torch.isfinite(x).all()
            maps.append(x.cpu().numpy())
            raw.append(dict(id=row["id"],product=product,role=row["role"],sha=tensor_hash(x),
                            score=float(x.topk(topn(s)).values.double().mean()),diff=float((control-x).abs().max())))
        np.save(OUT/f"maps-{s}.npy",np.stack(maps),allow_pickle=False)
        save(f"predictions-{s}.json",raw)
        protocols.append(dict(side=s,n=len(rows),k=topn(s),bank=tensor_hash(ref),max_abs=max(r["diff"] for r in raw)))
        print(product,protocols[-1])
    save("summary.json",dict(product=product,references=[r["id"] for r in refs],precheck=precheck,protocols=protocols))


def timed(offset):
    main,a,b,*prior=parents()
    sim=read(main)["sim"]
    cfg={p:read(sim)["scales"][p] for p in PRODUCTS}
    truth={}
    for p,run in zip(PRODUCTS,(a,b),strict=True):
        assert read(run)["product"]==p and read(run)["precheck"]
        for s in SIZES:
            for r in read(run,f"predictions-{s}.json"):
                truth[(f"fixed.23@{s}",r["id"])]=r["score"]
        earlier=read(main,p+".json")
        for key,vec in earlier["values"].items():
            for i,z in zip(earlier["ids"],vec,strict=True):
                truth[key+"@672",i]=z
    timing.measure(ARMS,4,request_factory=Compare,cuts=cfg,offset=offset)
    logs=[json.loads(s) for s in (OUT/"latency.jsonl").read_text().splitlines()]
    diff=[abs(r["score"]-truth[r["arm"],r["id"]]) for r in logs]
    assert max(diff)<1e-10,max(diff)
    save("checked.json",dict(rows=len(logs),same=sum(x==0 for x in diff),max_abs=max(diff)))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--product",choices=PRODUCTS+EXPAND)
    ap.add_argument("--side",type=int,choices=SIZES+(588,))
    ap.add_argument("--precheck",action="store_true")
    ap.add_argument("--offset",type=int,default=0)
    ap.add_argument("--profile",action="store_true")
    a=ap.parse_args()
    if a.profile:
        params=read(read(parents()[0])["sim"])["scales"]
        dispatch(params,Compare,ARMS)
    elif a.product:
        assert a.precheck or a.side
        quality(a.side,a.product,a.precheck)
    else:
        timed(a.offset)

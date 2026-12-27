"""T4b. Serial, current-RGB, eager or CUDA-graph vision prefixes.

Each suffix reads the hidden state of this request's just-completed first
stage. No labels, expected outputs or example identifiers enter run().
"""
from dataclasses import dataclass
import time
import torch
import torch.nn.functional as F
from contrast.runtime import spec


def lookup(bank,x):
    """Expose the per-patch FP32 distances that BlockBank reduces over q."""
    n,q,d=bank.shape
    assert x.shape==bank.shape
    unit=F.normalize(x.float().reshape(-1,d),dim=-1)
    y=unit.view(n,q,d).index_select(0,bank.order).reshape(len(bank.keys),-1,d)
    values=torch.bmm(y,bank.keys.transpose(1,2))
    dots=values.view(len(y),bank.tile**2,q,(bank.tile+2)**2,-1)
    raw=1-dots.masked_fill_(bank.far,-torch.inf).amax((-2,-1))
    cells=raw.amax(-1).flatten().index_select(0,bank.inverse)
    return raw,cells


@dataclass
class Output:
    hidden: torch.Tensor
    raw: torch.Tensor
    cells: torch.Tensor
    top: torch.Tensor


class Capture:
    def __init__(self,call,stream):
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            for _ in range(3):
                call()
        torch.cuda.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.out=call()
        self.graph.replay()
        torch.cuda.synchronize()

    def __call__(self):
        self.graph.replay()
        return self.out


class Runtime:
    def __init__(self,layouts,banks,norm,cut):
        self.layouts=layouts
        self.banks=banks
        self.norm=norm
        self.cut=cut
        self.captures={}
        self.build=[]

    def compute(self,key,base=None,x=None):
        size,side,depth=spec(key)
        layout=self.layouts[size,side]
        if base is None:
            state=layout.state()
        else:
            assert spec(base)[:2]==(size,side)
            state=layout.resume(x,spec(base)[2])
        layout.advance(state,depth)
        patches,cells=lookup(self.banks[key],state.raster())
        top=cells.topk(2 if side==392 else 6).values.double().mean()
        return Output(state.x,patches,cells,top)

    def capture(self,slots,seed):
        stream=torch.cuda.Stream()
        for layout in self.layouts.values():
            layout.send(layout.resize(seed))
        keys=[]
        for a,b,_ in slots:
            keys.append((None,a))
            if b:
                keys.append((a if spec(a)[:2]==spec(b)[:2] else None,b))
        for base,key in dict.fromkeys(keys):
            src=None if base is None else self.captures[None,base].out.hidden
            torch.cuda.synchronize()
            start=time.perf_counter()
            self.captures[base,key]=Capture(lambda:self.compute(key,base,src),stream)
            self.build.append(dict(base=base,key=key,seconds=time.perf_counter()-start,
                                   allocated_mib=torch.cuda.memory_allocated()/2**20,
                                   reserved_mib=torch.cuda.memory_reserved()/2**20))

    def stage(self,image,key,base=None,x=None):
        if base is None:
            layout=self.layouts[spec(key)[:2]]
            layout.send(layout.resize(image))
        if self.captures:
            out=self.captures[base,key]()
        else:
            out=self.compute(key,base,x)
        mu,sd=self.norm[key]
        return out,(float(out.top)-mu)/sd

    def run(self,image,slot):
        a,b,rule=slot
        out,first=self.stage(image,a)
        if rule=="fixed" or (rule=="band" and abs(first-self.cut[a])>1):
            return first,False
        base=a if spec(a)[:2]==spec(b)[:2] else None
        _,last=self.stage(image,b,base,out.hidden)
        return (first+last)*.5,True

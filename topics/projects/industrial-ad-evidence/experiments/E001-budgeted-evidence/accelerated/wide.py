"""T5. Current-image window execution with a single, independently reusable alarm policy."""
import math
from dataclasses import dataclass
import numpy as np
import torch
from accelerated.sequence import Policy,shuffle
from accelerated.retile import retile
from decision.sequence import ARMS as STEPS
from earlywin.width import Wide,DEPTHS

FOCUS=("tri12","clip12_100","four_wide")
WIDTHS=("mean384","fixed384","full")
FIXED=((12,),(14,),(16,),(18,),(20,),(23,),(12,20))


def policies(focus=FOCUS,fixed=FIXED,controls=None):
    result={}
    for levels in fixed:
        levels=tuple(levels)
        k="b"+"_".join(map(str,levels))
        result[k]=Policy(k,levels)
    for root in focus:
        pair,steps=STEPS[root]
        assert steps and steps[-1][0]==pair[0]
        for mode in ("all","need","shuffle"):
            if mode=="shuffle" and controls is not None and root not in controls:
                continue
            name=root+"."+mode
            taps=tuple(d for d,r in steps)+(pair[-1],)
            result[name]=Policy(name,taps,steps,mode)
    return result


def install(layout,images):
    runtime=Wide(layout,images)
    for d in DEPTHS:
        runtime.model.banks[d]=retile(runtime.model.banks[d])
    return runtime


def normal(table,specs):
    assert table.shape==(16,len(DEPTHS))
    mu={}; sd={}; z={}
    for j,d in enumerate(DEPTHS):
        v=np.ascontiguousarray(table[:,j],dtype=np.float64)
        mu[d],sd[d]=float(v.mean()),float(v.std())
        assert sd[d]>1.e-8
        z[d]=((v-mu[d])/sd[d]).tolist()
    cut={a.label:max(a.combine(x) for x in zip(*(z[d] for d in a.levels),strict=True)) for a in specs.values()}
    return dict(raw=table.tolist(),mu=mu,sd=sd,z=z,cut=cut)


def calibrate(runtime,width,images,specs):
    assert len(images)==16
    output=[]
    for im in images:
        maps=runtime.maps(im,width)
        output.append(maps.topk(2).values.double().mean(-1))
    return normal(torch.stack(output).cpu().numpy(),specs)


@dataclass
class Detector:
    runtime: Wide
    width: str
    stats: dict

    def score(self,image,arm,forced=None):
        t=self.stats["cut"][arm.label]
        mu=self.stats["mu"]
        sd=self.stats["sd"]
        explicit=arm.kind in ("need","shuffle")
        state=self.runtime.start(image,self.width)
        raw=[]; z=[]
        for i,d in enumerate(arm.levels):
            self.runtime.advance(state,d)
            top=self.runtime.read_map(state).topk(2).values.double().mean()
            if explicit:
                raw.append(float(top))
                v=(raw[-1]-mu[d])/sd[d]
                z.append(v)
                if arm.kind=="shuffle":
                    if d==forced:
                        break
                elif i<len(arm.guards):
                    r=arm.guards[i][1]
                    if v+r<=t or v-r>t:
                        break
            else:
                raw.append(top)
        if not explicit:
            raw=torch.stack(raw).tolist() if len(raw)>1 else [float(raw[0])]
            z=[(x-mu[d])/sd[d] for x,d in zip(raw,arm.levels,strict=True)]
        assert all(map(math.isfinite,z))
        return arm.score(z,t),arm.levels[len(z)-1],tuple(z),tuple(raw)

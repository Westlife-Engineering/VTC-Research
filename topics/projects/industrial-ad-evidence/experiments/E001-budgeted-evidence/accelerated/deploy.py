"""One product and one 7B policy. Fit and rebuild banks without any development predictions."""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from contrast.runtime import spec
from accelerated.front import Layout
from accelerated.static import Runtime,lookup
from accelerated.fusion import Online,BAND,B,TRIPLE,FUSED,ROUTES,LABEL
from synth.blocked import BlockBank

POLICIES={LABEL[k]:k for k in (B,BAND,TRIPLE)}


@dataclass
class Detector:
    runtime: Runtime
    arm: str
    threshold: float

    @torch.inference_mode()
    def score(self,rgb):
        value,extra=Online(self.runtime,None).run(rgb,self.arm,"cached")
        return dict(score=value,called=extra and self.arm in ROUTES,alert=value>self.threshold)


def layers(arm):
    return ROUTES[arm] if arm in ROUTES else FUSED[arm] if arm in FUSED else (arm,)


@torch.inference_mode()
def bank(layout,arm,refs):
    assert len(refs)==8
    outputs={key:[] for key in layers(arm)}
    for rgb in refs:
        state=layout.begin(rgb)
        for key in outputs:
            z=layout.advance(state,spec(key)[2]).raster()
            outputs[key].append(F.normalize(z.float(),dim=-1))
    return {key:BlockBank(torch.stack(features),tile=7) for key,features in outputs.items()}


@torch.inference_mode()
def fit(layout,arm,banks,images):
    assert len(images)==16 and tuple(banks)==layers(arm)
    raw={key:[] for key in banks}
    for image in images:
        st=layout.begin(image)
        for key in banks:
            z=layout.advance(st,spec(key)[2]).raster()
            _,cells=lookup(banks[key],z)
            raw[key].append(float(cells.topk(2).values.double().mean()))
    scores={}
    norm={}
    cut={}
    for key,values in raw.items():
        a=np.asarray(values,dtype=np.float64)
        mu,sd=float(a.mean()),float(a.std())
        assert sd>1.e-8
        norm[key]=mu,sd
        scores[key]=(a-mu)/sd
        cut[key]=float(scores[key].max())
    value=sum(scores.values())/len(scores)
    go=np.zeros(16,dtype=bool)
    if arm in ROUTES:
        first=next(iter(scores))
        go=np.abs(scores[first]-cut[first])<=1.
        value=np.where(go,value,scores[first])
    runtime=Runtime({("7B",392):layout},banks,norm,cut)
    model=Detector(runtime,arm,float(value.max()))
    return model,dict(raw=raw,norm=norm,cut=cut,scores=value.tolist(),called=go.tolist(),threshold=model.threshold)


@torch.inference_mode()
def detector(engine,policy,refs,normal):
    """All inputs are decoded RGB images, with the same 8 references and 16 training normals."""
    arm=POLICIES[policy]
    layout=Layout(engine,392)
    banks=bank(layout,arm,refs)
    return fit(layout,arm,banks,normal)[0]

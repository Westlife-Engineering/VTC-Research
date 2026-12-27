"""T4f. Fixed fusions and online M05 calls using genuine current-image stage outputs."""
from contrast.runtime import spec
import torch

A="7B.392.b16"
B="7B.392.b18"
C="7B.392.b23"
D="7B.392.b12"
E="7B.392.b20"
F="3B.672.b23"
DUAL=A+"+"+B+"/always"
TRIPLE=D+"+"+A+"+"+B+"/always"
BAND=A+"+"+C+"/band"
ALWAYS=A+"+"+C+"/always"
CROSS=E+"+"+F+"/band"
EARLY=D+"+"+A+"/always"
TWENTY=D+"+"+E+"/always"
ROUTE=D+"+"+E+"/band"
FUSED={DUAL:(A,B),TRIPLE:(D,A,B),ALWAYS:(A,C),EARLY:(D,A),TWENTY:(D,E)}
LABEL={B:"b18",BAND:"band16_23",ALWAYS:"b16_23",DUAL:"b16_18",TRIPLE:"b12_16_18",
       EARLY:"b12_16",TWENTY:"b12_20",ROUTE:"band12_20",CROSS:"cross"}
ROUTES={BAND:(A,C),ROUTE:(D,E),CROSS:(E,F)}
POINTS=[B,BAND,ALWAYS,CROSS,DUAL,TRIPLE]


def schedule():
    items=[]
    for arm in POINTS:
        items.extend([(arm,"cached"),(arm,"parallel")])
        if arm in FUSED:
            items.append((arm,"sync"))
    return items+[(a,"cached") for a in (EARLY,TWENTY,ROUTE)]


class Online:
    """No query ID, fitted predictions, dev target or oracle available here."""
    def __init__(self,runtime,stripes):
        self.runtime=runtime
        self.stripes=stripes

    def submit(self,image,key,striped,prior=None,x=None):
        engine=self.runtime
        if prior is None:
            grid=engine.layouts[spec(key)[:2]]
            rgb=self.stripes(image,grid.side) if striped else grid.resize(image)
            grid.send(rgb)
        return engine.compute(key,prior,x)

    def z(self,key,raw):
        mu,sd=self.runtime.norm[key]
        return (raw-mu)/sd

    def run(self,image,arm,mode):
        striped=mode.startswith("parallel")
        if arm in FUSED and mode!="sync":
            keys=FUSED[arm]
            tops=[]
            previous=None
            x=None
            for k in keys:
                result=self.submit(image,k,striped,previous,x)
                tops.append(result.top)
                previous=k
                x=result.hidden
            values=torch.stack(tops).tolist()
            return sum(self.z(k,v) for k,v in zip(keys,values,strict=True))/len(keys),True
        first=arm.split("+")[0]
        z=self.submit(image,first,striped)
        start=self.z(first,float(z.top))
        if arm==B or (arm.endswith("/band") and abs(start-self.runtime.cut[first])>1.):
            return start,False
        if arm==CROSS:
            second=self.submit(image,F,striped)
            return .5*(start+self.z(F,float(second.top))),True
        keys=ROUTES[arm] if arm in ROUTES else FUSED[arm]
        scores=[start]
        for a,b in zip(keys,keys[1:]):
            z=self.submit(image,b,striped,a,z.hidden)
            scores.append(self.z(b,float(z.top)))
        return sum(scores)/len(scores),True

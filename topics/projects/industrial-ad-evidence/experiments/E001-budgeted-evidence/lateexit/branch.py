"""DINO69c. Reusable first read, continued final read and hard decisions."""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.static import Capture
from fastpixels import device_rgb
from mapfusion.subpixel import SUB,move
from reexpand.core import apply
from reexpand.stage import Stage
from reviewpath.live import style
from smalltower.service import upload
from subpatch.features import quantize
from subpatch.online import local
from subpatch.service import local_features


@dataclass(frozen=True)
class Gate:
    peak_x:float
    sd_x:float
    peak_y:float
    sd_y:float
    threshold:float
    mode:str
    radius:float=1.

    def early(self,x):
        return (x-self.peak_x)/self.sd_x

    def final(self,y):
        return (y-self.peak_y)/self.sd_y

    def need(self,u):
        return (u+self.radius>self.threshold) & ((self.mode=="neg") | (u-self.radius<=self.threshold))


def train_gate(x,y,mode,radius=1.):
    assert len(x)==len(y)==46 and mode in ("neg","band","always")
    a,b=x[:16],y[:16]
    assert min(a.std(),b.std())>1.e-8
    peak_x,sd_x,peak_y,sd_y=map(float,(a.max(),a.std(),b.max(),b.std()))
    u=(x[16:]-peak_x)/sd_x
    v=(y[16:]-peak_y)/sd_y
    if mode!="always":
        v=np.minimum(v,u+radius)
        if mode=="band":
            v=np.maximum(v,u-radius)
    return Gate(peak_x,sd_x,peak_y,sd_y,float(np.sort(v)[-2]),mode,radius)


class First(Stage):
    """The first result is restored just for lookup. The tail consumes compact."""
    def encode(self,pixels):
        t=self.tower
        r=self.route
        z=apply(t.network,t.network.embeddings(t.normalize(pixels)),0,3)
        third=t.tap(z,784)
        q=F.normalize(third.float(),dim=-1)
        dist=torch.bmm(q,self.early.transpose(1,2)).view(784,4,8,4)
        priority=(1-dist.amax((2,3))).amax(1)
        fine,outer,phase=self.layout.indices(priority)
        compact,archived=self.layout.fold(z,fine,outer,phase)
        z=apply(t.network,compact,3,r.stop)
        first=t.tap(self.layout.unfold(z,archived,fine,outer),784)
        return first,third,z,archived,fine,outer

    def resume(self,end):
        _,_,z,archived,fine,outer=self.capture.out
        t=self.tower
        last=apply(t.network,z,self.route.stop,end)
        return t.tap(self.layout.unfold(last,archived,fine,outer),784)

    def tail(self,end=12):
        return Capture(lambda:self.resume(end),torch.cuda.Stream())


def decision(actor,image,front,tail,early,late,gate,forced=None):
    z,h,*_=upload(front,device_rgb(image))
    pair=actor.banks[late][0]
    # The early bank is the first member of the fused bank. No third resident bank.
    bank=pair.a
    a,ids,prework,prerounds=bank.complete(z,"far32")
    x,i,j=torch.cat((a[None],ids.double())).cpu().tolist()
    u=gate.early(x)
    go=bool(forced if forced is not None else (gate.mode=="always" or gate.need(u)))
    rule=late if go else early
    if go:
        full=tail()
        p=F.normalize(z.float().view(-1,384),dim=-1)
        q=F.normalize(full.float().view(-1,384),dim=-1)
        value,ids,work,rounds=pair.complete(p,q)
        score,g,hx=torch.cat((value[None],ids.double())).cpu().tolist()
        points=[int(g),int(hx)]
        flag=gate.final(score)>gate.threshold
    else:
        score=x
        points=[int(i),int(j)]
        flag=u>gate.threshold
        work,rounds=prework,prerounds
    center=shape=pix=near=t=None
    if flag:
        tab=actor.tab[784]
        if go:
            near=pair.local(p,q,ids,tab).cpu().numpy()
        else:
            p=F.normalize(z.float().view(-1,384),dim=-1)
            near=local(bank,p,ids,tab)[0].cpu().numpy()
        work+=18
        pos=tab[1].index_select(0,ids)
        t=F.normalize(h.view(-1,384).index_select(0,pos).float(),dim=1).half().cpu().numpy()
        mu,sd,_=actor.norm[rule]
        f=local_features("VH",(near.astype(float)-mu)/sd,None,t.astype(float))
        delta=quantize(f@actor.head[0]+actor.head[1])
        center=move(np.array(points),56,delta).tolist()
        shape=style(center,SUB*56,"inverse")
        pix=actor.review(center,SUB*56,shape)
    costs=actor.cost[rule]
    tile=bank.step
    total=(work+4*tile**2)*(2 if go else 1)+(prework+4*tile**2 if go else 0)
    lookup=8*3136*total
    out=dict(flag=flag,score=score,ix=points,cut=gate.threshold,side=784,center=center,style=shape,
            called=go,size=8,rounds=rounds,work=work,tile=tile,full=rounds==3 or prerounds==3,
            dots=lookup+costs["early"],lookup=lookup,first_score=x,first_ix=[int(i),int(j)],
            first_work=prework,first_rounds=prerounds,go=go,**costs)
    return out,pix,near,t

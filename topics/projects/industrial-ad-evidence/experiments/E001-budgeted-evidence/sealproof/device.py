"""Standalone predictor bundled by D65b. Receives PIL images, a tower choice and numeric rules."""
import base64
import ctypes as ct
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from fastpixels import prepare,device_rgb
from layers import (PeakBank,Program,Small,SUB,apply,grid,local,local_features,move,quantize,
                    raster,request,sha,style,timed,upload)


HERE=Path(__file__).resolve().parent
ARMS={"s672":672,"s784":784,"m392":784}


class Review:
    def __init__(self):
        self.lib=ct.CDLL(str(HERE/"pixels.so"))
        self.fn=self.lib.ordered_pixels
        self.fn.argtypes=[ct.c_int]*5+[ct.c_void_p]
        self.fn.restype=ct.c_int

    def __call__(self,point,n,shape):
        a,b=map(int,point)
        assert 0<=min(a,b)<max(a,b)<n*n and n in (720,840)
        out=np.empty(2048,np.int32)
        assert self.fn(n,a,b,{"circle":0,"axis":1}[shape],2048,out.ctypes.data)>0
        return out


class Vision(Program):
    def __init__(self,tower,name):
        self.name=name
        if name=="m392":
            self.early=torch.zeros((784,32,384),device=tower.device)
            self.exclude=torch.zeros(8,device=tower.device,dtype=torch.bool)
            self.cells=torch.arange(3136,device=tower.device).view(28,2,28,2).transpose(1,2).reshape(784,4)
        super().__init__(tower,ARMS[name])

    def encode(self,pixels):
        t=self.tower
        x=apply(t.network,t.network.embeddings(t.normalize(pixels)),0,3)
        h=t.tap(x,self.side)
        if self.name=="s784":
            return t.tap(apply(t.network,x,3,11),784),h,x.new_empty(0,dtype=torch.long)
        if self.name=="s672":
            return t.tap(apply(t.network,x,3,11),672),h,x.new_empty(0,dtype=torch.long)
        q=F.normalize(h.float(),dim=-1)
        distance=torch.bmm(q,self.early.transpose(1,2)).view(784,4,8,4)
        distance.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        rank=(1-distance.amax((2,3))).amax(1).argsort(stable=True,descending=True)
        fine=self.cells.index_select(0,rank[:392]).flatten().sort().values
        retired=self.cells.index_select(0,rank[392:].sort().values).flatten()
        sep=x[:,1:].index_select(1,retired).view(1,392,4,384)
        mu=sep.float().mean(2).to(x.dtype)
        compact=torch.cat((x[:,:1],x[:,1:].index_select(1,fine),mu),1)
        y=apply(t.network,compact,3,11)
        restored=(sep.float()+(y[:,1569:].float()-mu.float()).unsqueeze(2)).to(y.dtype)
        full=x.new_empty((1,3136,384))
        full.index_copy_(1,fine,y[:,1:1569])
        full.index_copy_(1,retired,restored.view(1,-1,384))
        return t.tap(torch.cat((y[:,:1],full),1),784),h,fine


def payload(array,dtype):
    return base64.b64encode(array.astype(dtype,copy=False).tobytes()).decode("ascii")


class Predictor:
    def __init__(self):
        self.engine=Review()
        self.tab={n:grid(n) for n in (672,784)}
        with np.load(HERE/"head.npz",allow_pickle=False) as f:
            self.w,self.b=f["w"],f["b"]
        assert self.w.shape==(6,406,2) and self.b.shape==(6,2)
        self.model,start=timed(lambda:Small("asset.json"))
        _,resize=timed(lambda:prepare([672,784]))
        self.stage,compile_time=timed(lambda:{k:Vision(self.model,k) for k in ARMS})
        self.startup=dict(model=start,resize=resize,programs=compile_time)

    def support(self,images):
        assert len(images)==8
        self.banks={}
        def create():
            # All captured outputs are overwritten by the next call, so snapshot each one.
            refs=[device_rgb(img) for img in images]
            early=[]
            chosen={}
            for k,side in ARMS.items():
                program=self.stage[k]
                if k=="m392":
                    program.early.copy_(torch.stack(early).permute(1,0,2,3).reshape(784,32,384).contiguous())
                features=[]
                keep=[]
                for i,im in enumerate(refs):
                    if k=="m392":
                        program.exclude[i]=True
                    a,h,ix=upload(program,im)
                    features.append(a.clone())
                    keep.append(ix.clone())
                    if k=="s784":
                        early.append(F.normalize(h.float(),dim=-1).clone())
                    if k=="m392":
                        program.exclude[i]=False
                chosen[k]=sha(torch.stack(keep).cpu().numpy().astype("<u2").tobytes())
                self.banks[k]=PeakBank(torch.stack(features),side)
            return chosen
        selection,measurement=timed(create)
        return dict(selection=selection,latency=measurement,resident_mib=torch.cuda.memory_allocated()/2**20)

    def sample(self,image):
        rgb=device_rgb(image)
        scores={}
        for k in ARMS:
            z=upload(self.stage[k],rgb)[0]
            bank=self.banks[k]
            dist=bank.whole(F.normalize(z.float().view(-1,384),dim=1))
            scores[k]=float(bank.choose(dist,"far32")[0])
        return scores

    def infer(self,img,k,dense,rule):
        z,h,kept=upload(self.stage[k],device_rgb(img))
        bank=self.banks[k]
        n=ARMS[k]//14
        if dense:
            q=F.normalize(z.float().view(-1,384),dim=1)
            field=bank.whole(q)
            value,_,ids=bank.choose(field,"far32")
            work,rounds=n*n,1
        else:
            value,ids,work,rounds=bank.complete(z,"far32")
        s,i,j=torch.cat((value[None],ids.double())).cpu().tolist()
        alert=s>rule["cut"]
        center=shape=ordered=near=tap=None
        if dense or alert:
            tab=self.tab[ARMS[k]]
            if dense:
                near=raster(field,n)[tab[0].index_select(0,ids)]
            else:
                q=F.normalize(z.float().view(-1,384),dim=1)
                near=local(bank,q,ids,tab)[0]
                work+=18
            index=tab[1].index_select(0,ids)
            tap=F.normalize(h.view(-1,384).index_select(0,index).float(),dim=1).half().cpu().numpy()
            near=near.cpu().numpy()
            x=local_features("VH",(near.astype(float)-rule["mean"])/rule["sd"],None,tap.astype(float))
            delta=np.stack([x@w+b for w,b in zip(self.w,self.b,strict=True)]).mean(0)
            center=move(np.array([int(i),int(j)]),n,quantize(delta)).tolist()
            shape=style(center,n*SUB,"inverse")
            ordered=self.engine(center,n*SUB,shape)
        strict=None if rule["strict"] is None else s>rule["strict"]
        fields=dict(score=s,ix=[int(i),int(j)],alert=alert,strict=strict,center=center,shape=shape,work=work,rounds=rounds)
        return fields,ordered,near,tap,kept

    def query(self,image,k,dense,rule):
        (z,pixels,near,tap,ix),latency=request(lambda obj:self.infer(obj,k,dense,rule),image)
        z.update(latency=latency,selection=sha(ix.cpu().numpy().astype("<u2").tobytes()),
                 ordered=None,near=None,tap=None)
        if pixels is not None:
            z.update(ordered=payload(pixels,"<i4"),near=payload(near,"<f4"),tap=payload(tap,"<f2"))
        return z

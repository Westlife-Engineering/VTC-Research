"""DINO54c. Identity-free GPU scorer. stdin carries commands, then raw uint8 RGB only."""
import os
from pathlib import Path
import sys

if __name__=="__main__":
    sys.path[:0]=[str(Path.home()/"vtc-envs/e008-train/site"),str(Path(__file__).resolve().parents[1])]
    # Keep library messages out of the framed protocol.
    CHANNEL=os.fdopen(os.dup(1),"wb",buffering=0)
    os.dup2(2,1)

import base64
import json
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from blind.guard import stable,require
from common import OUT,expired,sha,cutoff
from fastpixels import prepare,device_rgb
from fastpixels.probe import runtime
from mapfusion.subpixel import move,SUB
from reexpand.stage import Route,programs,build
from reservoir.bank import Packed
from reviewpath.cpu import Review
from reviewpath.live import style
from sealstage.rules import ASSET,ARMS,SIZES
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload
from smalltower.stream import request
from subpatch.features import quantize
from subpatch.online import grid,local
from subpatch.service import local_features
from timing import observe


def send(msg):
    payload=stable(msg)+b"\n"
    require(len(payload)<65000,"response bound")
    CHANNEL.write(payload)


def read_image():
    expired()
    raw=sys.stdin.buffer.read(3145728)
    require(len(raw)==3145728,"incomplete RGB")
    return Image.frombytes("RGB",(1024,1024),raw)


class Current:
    def __init__(self):
        self.routes=dict(zip(ARMS,(Route(784,11),Route(784,11,3,11,392,"mean")),strict=True))
        self.review=Review()
        self.tab=grid(784)
        with np.load(OUT/"head.npz",allow_pickle=False) as z:
            self.w,self.b=z["w"],z["b"]
        require(self.w.shape==(6,406,2) and self.b.shape==(6,2),"head shape")
        self.asset,loaded=timed(lambda:Small(ASSET))
        _,resize=timed(lambda:prepare(784))
        (self.stages,self.taps),capture=timed(lambda:programs(self.asset,tuple(self.routes.values())))
        self.meta=dict(model=loaded,resize=resize,capture=capture,compiler=self.review.meta,env=runtime())

    def score(self,rgb,r):
        # Full, unmasked nearest-neighbor score for every fit and surrogate calibration image.
        z=upload(self.stages[r],rgb)[0]
        d=self.banks[r][0]
        return float(d.choose(d.whole(F.normalize(z.float().view(-1,384),dim=1)),"far32")[0])

    def start(self,n):
        require(type(n) is int and n in SIZES,"threshold sample count")
        self.banks=None
        refs=[device_rgb(read_image()) for _ in range(8)]
        train=[device_rgb(read_image()) for _ in range(16)]
        donors=[device_rgb(read_image()) for _ in range(n)]
        self.banks,init=timed(lambda:build(self.stages,self.taps,refs))
        self.rules={}
        def prepare_rules():
            for k,r in self.routes.items():
                fit=[self.score(x,r) for x in train]
                scores=[self.score(x,r) for x in donors]
                mu,sd=float(np.mean(fit)),float(np.std(fit))
                require(np.isfinite([*fit,*scores]).all() and sd>1.e-8,"unstable normal scale")
                self.rules[k]=dict(train=fit,donors=scores,mean=mu,sd=sd,cut=cutoff(scores),strict=cutoff(scores,True),
                     chosen=sha(self.banks[r][1].cpu().numpy().astype("<u2").tobytes()))
        _,fit=timed(prepare_rules)
        del refs,train,donors
        self.memory=torch.cuda.memory_allocated()/2**20
        return dict(rules=self.rules,build=init,fit=fit,resident=self.memory)

    def run(self,img,k,dense):
        r=self.routes[k]
        rule=self.rules[k]
        bank=self.banks[r][0]
        z,h3,kept=upload(self.stages[r],device_rgb(img))
        q=F.normalize(z.float().view(-1,384),dim=-1)
        field=None
        if dense:
            field=bank.whole(q)
            value,_,ix=bank.choose(field,"far32")
            work,rounds=3136,1
        else:
            # Same upper-bound and tie policy as D37. Reuse the unit vectors for the local neighborhood.
            value,ix,work,rounds,_=Packed.solve(bank,q,"far32",bank,bank.step)
        s,i,j=torch.cat((value[None],ix.double())).cpu().tolist()
        alert=s>rule["cut"]
        center=shape=pixels=near=tap=None
        if alert or dense:
            if dense:
                near=raster(field,56)[self.tab[0].index_select(0,ix)]
            else:
                near=local(bank,q,ix,self.tab)[0]
                work+=18
            index=self.tab[1].index_select(0,ix)
            tap=F.normalize(h3.view(-1,384).index_select(0,index).float(),dim=1).half().cpu().numpy()
            near=near.cpu().numpy()
            x=local_features("VH",(near.astype(float)-rule["mean"])/rule["sd"],None,tap.astype(float))
            pred=np.stack([x@w+b for w,b in zip(self.w,self.b,strict=True)]).mean(0)
            center=move(np.array([int(i),int(j)]),56,quantize(pred)).tolist()
            shape=style(center,56*SUB,"inverse")
            pixels=self.review(center,56*SUB,shape)
        ret=dict(score=s,ix=[int(i),int(j)],alert=alert,strict=s>rule["strict"],center=center,shape=shape,
                 work=work,rounds=rounds,dense=dense)
        return ret,pixels,near,tap,kept

    def answer(self,img,k,dense):
        (ret,pixels,near,tap,kept),l=request(lambda im:self.run(im,k,dense),img)
        ret.update(selection=sha(kept.cpu().numpy().astype("<u2").tobytes()),latency=l,
                   neighborhood=None,tap=None,ordered=None)
        if pixels is not None:
            require(pixels.dtype==np.int32 and pixels.shape==(2048,),"pixels")
            ret.update(neighborhood=sha(near.tobytes()),tap=sha(tap.tobytes()),
                       ordered=base64.b64encode(pixels.astype("<i4").tobytes()).decode("ascii"))
        return ret


@torch.inference_mode()
def main():
    require(not {"IED_MANIFEST","IED_EXP","PYTHONPATH"}.intersection(os.environ),"unexpected environment")
    with observe():
        net=Current()
        send(dict(ready=net.meta,head=sha((OUT/"head.npz").read_bytes())))
        started=False
        while True:
            expired()
            raw=sys.stdin.buffer.readline(64)
            require(raw.endswith(b"\n"),"command")
            msg=json.loads(raw)
            require(stable(msg)+b"\n"==raw and isinstance(msg,dict),"framing")
            if set(msg)=={"start"}:
                send(net.start(msg["start"]))
                started=True
            elif set(msg)=={"arm","dense"}:
                require(started and msg["arm"] in ARMS and type(msg["dense"]) is bool,"request")
                send(net.answer(read_image(),msg["arm"],msg["dense"]))
            elif msg=={"finish":True}:
                send(dict(closed=True))
                break
            else:
                raise ValueError("unexpected command")


if __name__=="__main__":
    main()

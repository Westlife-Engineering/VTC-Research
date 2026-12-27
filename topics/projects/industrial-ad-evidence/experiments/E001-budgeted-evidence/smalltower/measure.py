"""DINO3b. Paired RGB-to-host binary timing, retiled Qwen vs DINOv2-S/14.

All encoders, per-product banks and runtime state co-reside. Bank construction
and normal scores are measured separately from online RGB requests.
"""
import json,time
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,save
from contrast.score import P
from contrast.standalone import VisualOnly
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import read,parents
from accelerated.bench import stamp,timed
from accelerated.retile import StripedLayout
from accelerated.wide import Detector,calibrate,install,policies
from smalltower.encoder import Small
from smalltower.resize import Tiles,SIZES
from synth.blocked import BlockBank
from timing import observe

SMALL={f"D{s}":(s,"global") for s in SIZES}|{f"L{s}":(s,"local") for s in (392,672)}
QWEN={"Qtri":"tri12.need","Q14":"b14","Q16":"b16","Q20":"b20"}


class Whole:
    def __init__(self,ref):
        self.keys=ref.permute(1,0,2,3).reshape(-1,384).contiguous()
        self.size_bytes=self.keys.numel()*self.keys.element_size()

    def __call__(self,x):
        unit=F.normalize(x.float().reshape(-1,384),dim=-1)
        dots=(unit@self.keys.T).amax(-1)
        return (1-dots.view(-1,4)).amax(-1)


class Service:
    def __init__(self,model,side,mode,refs):
        self.model=model
        self.side=side
        keys=F.normalize(torch.stack([self.feat(im) for im in refs]).float(),dim=-1)
        self.bank=Whole(keys) if mode=="global" else BlockBank(keys,7 if side==392 else 4)

    def feat(self,im):
        return self.model.features(im,self.side,(12,))[12]

    def raw(self,im):
        return float(self.bank(self.feat(im)).topk(2).values.double().mean())

    def fit(self,images):
        raw=[self.raw(im) for im in images]
        self.cut=max(raw)
        return raw

    def score(self,im):
        v=self.raw(im)
        return v>self.cut,12,(),(v,)


def qkey(name):
    return "tri12" if name=="Qtri" else "only"+name[1:]


def run(p,layout,tower,curves,u,out):
    rows,h,_,refs=groups(p)
    ctrl=read(curves,p+".json")
    old=read(u,p+".json")
    assert ctrl["ids"]==old["ids"]==[r["id"] for r in rows+h]
    train=list(map(load_rgb,rows[:16]))
    normal=list(map(load_rgb,refs))
    dev=rows[16:]
    images=list(map(load_rgb,dev))
    runtime,build=timed(lambda:install(layout,normal))
    specs={a:policies()[a] for a in QWEN.values()}
    cfg,fit=timed(lambda:calibrate(runtime,"full",train,specs))
    detector=Detector(runtime,"full",cfg)
    expected={}
    score={}
    cut={}
    metadata=dict(ids=[r["id"] for r in dev],references=[r["id"] for r in refs],
        train=[r["id"] for r in rows[:16]],q_build=build,q_fit=fit,q_settings=cfg,small={},
        q_banks={d:b.size_bytes for d,b in runtime.model.banks.items()})
    for arm,name in QWEN.items():
        spec=specs[name]
        score[arm]=lambda im,a=spec:detector.score(im,a)
        cut[arm]=cfg["cut"][name]
        plan=old["plans"]["full"][qkey(arm)]
        assert abs(plan["cut"]-cut[arm])<1.e-10
        expected[arm]=(np.asarray(plan["scores"])>plan["cut"],np.asarray(plan["depth"]),None)
    for arm,(side,mode) in SMALL.items():
        expired()
        reference=np.asarray(ctrl["scores"][f"{side}.half.b12.{mode}.cell2"])
        s,load=timed(lambda:Service(tower,side,mode,normal))
        scores,setup=timed(lambda:s.fit(train))
        score[arm]=s.score
        cut[arm]=s.cut
        err=float(np.max(np.abs(reference[:16]-scores)))
        assert err<2.e-6,(arm,err)
        metadata["small"][arm]=dict(load=load,setup=setup,size=s.bank.size_bytes,fit=scores,error=err)
        expected[arm]=(reference>max(reference[:16]),np.full(len(reference),12),reference)
    order=list(score)
    j=3*P.index(p)%len(order)
    order=order[j:]+order[:j]
    base=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(**metadata,order=order,cut=cut,resident_mib=base))
    count=0
    seen={}
    for phase in ("warm","forward","reverse"):
        pos=list(range(len(images)))
        if phase=="warm":
            pos=pos[:10]
        if phase=="reverse":
            pos.reverse()
            order.reverse()
        for arm in order:
            expired()
            fn=score[arm]
            alarm,d,raw=expected[arm]
            for index in pos:
                im=images[index]
                torch.cuda.reset_peak_memory_stats()
                start=stamp()
                t=time.process_time_ns()
                event=fn(im)
                ms=(stamp()-start)/1.e6
                cpu=(time.process_time_ns()-t)/1.e6
                alert,depth,z,v=event
                assert seen.setdefault((arm,index),event)==event
                k=index+16
                error=float(abs(v[0]-raw[k])) if raw is not None else None
                assert error is None or error<2.e-6,(p,arm,k,error)
                assert alarm[k]==alert and d[k]==depth,(p,arm,k,alert,depth,alarm[k],d[k])
                peak=torch.cuda.max_memory_allocated()/2**20
                record=dict(phase=phase,product=p,id=dev[index]["id"],index=index,arm=arm,
                        alert=alert,depth=depth,z=z,raw=v,threshold=cut[arm],ms=ms,cpu_ms=cpu,
                        error=error,peak_mib=peak,above_mib=peak-base,reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                print(json.dumps(record,allow_nan=False),file=out)
                count+=1
            out.flush()
        print(p,phase,len(pos),len(order),count,flush=True)
    assert len(seen)==len(images)*len(order)
    return count


@torch.inference_mode()
def main():
    ctrl,u,curve,asset,pixels=parents()[:5]
    assert read(pixels)["usable"]==list(SIZES)
    assert read(pixels)["curves"]==curve
    pool=Tiles(4)
    try:
        with observe(),(OUT/"latency.jsonl").open("x") as out:
            tower,dino=timed(lambda:Small(asset))
            tower.resize=pool
            model,qwen=timed(lambda:VisualOnly(read(ctrl)["source"],"7B"))
            layout,prep=timed(lambda:StripedLayout(model,pool))
            total=sum(run(p,layout,tower,curve,u,out) for p in P)
    finally:
        pool.close()
    assert total==(2*506+6*10)*(len(QWEN)+len(SMALL))
    save("summary.json",dict(ctrl=ctrl,u=u,curves=curve,asset=asset,pixels=pixels,workers=4,batch=1,
          dino=dino,qwen=qwen,layout=prep,small=SMALL,q=QWEN,total=total,warm=10,products=P,
          precision="FP16 encoders. FP32 normalized cosine. Strict comparison to max of 16 trainfit, per arm.",
          resident="Both models, all banks and shared runtime objects. Per-product preloaded RGB excluded."))


if __name__=="__main__":
    main()

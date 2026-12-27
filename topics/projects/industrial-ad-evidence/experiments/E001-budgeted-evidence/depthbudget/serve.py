"""D36d. Replayable prefix and true suffix. Live uint8 RGB to ordered review pixels."""
import json,sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from accelerated.static import Capture
from common import OUT,expired,save,parent_file,sha
from fastpixels import device_rgb,prepare,resize
from roles.data import load_rgb
from evidence.verify import groups
from scorecard import parents,read
from smalltower.stream import cycle,request
from smalltower.peaks import PeakBank,raster
from reviewpath.cpu import Review
from subpatch.online import grid,local
from subpatch.features import quantize
from subpatch.service import local_features
from mapfusion.subpixel import move,SUB
from timing import observe
from contrast.score import P
from depthbudget.design import Arm,derive,choose,ranks,data,shapes
from depthbudget.dense import need,evaluate


def settings(target):
    fixed=[Arm(s,d,k) for s,d,k in ((336,12,"g2"),(504,11,"g2"),(504,12,"g2"),
           (588,11,"far32"),(588,12,"g2"),(588,12,"far32"),(672,11,"far32"),(672,12,"far32"))]
    fixed+=[Arm(target,d,"far32") for d in (6,9,11,12)]
    fixed+=[Arm(target,11,"g2"),Arm(target,12,"g2")]
    arms=list(dict.fromkeys(fixed))
    for d in (6,9,11):
        arms+=[Arm(target,d,"far32","r15",route) for route in ("need","full","draw")]
    for mode in ("veto","rescue","mean"):
        arms.append(Arm(target,9,"far32",mode,"last" if mode=="mean" else "need"))
    return {a.name:a for a in arms}


class Graph:
    def __init__(self,tower,side,step,resume):
        self.tower=tower
        self.side=side
        self.step=step
        self.input=torch.zeros((side,side,3),dtype=torch.uint8,device="cuda")
        self.prefix=Capture(self.start,torch.cuda.Stream())
        if resume:
            self.suffix=Capture(self.end,torch.cuda.Stream())

    def start(self):
        t=self.tower
        x=t.network.embeddings(t.normalize(self.input))
        for j in range(self.step):
            x=t.network.encoder.layer[j](x)[0]
            if j==2:
                third=t.tap(x,self.side)
        return x,third,t.tap(x,self.side)

    def end(self):
        x=self.prefix.out[0]
        for j in range(self.step,12):
            x=self.tower.network.encoder.layer[j](x)[0]
        return self.tower.tap(x,self.side)

    def run(self,rgb):
        self.input.copy_(resize(rgb,self.side))
        _,third,z=self.prefix()
        return third,z


def definitions(arms):
    result={}
    for a in arms.values():
        result[a.first]=a.side,a.depth,a.key
        if a.mode!="only":
            result[a.last]=a.side,12,a.key
    return result


class Pipeline:
    def __init__(self,arms,graphs,review,refs,head):
        self.review=review
        self.graphs=graphs
        self.head=head
        self.arms=arms
        self.view=definitions(arms)
        self.lookups={s:grid(s) for s,d in graphs}
        self.banks={}
        for k,prog in graphs.items():
            reference=torch.stack([prog.run(r)[1].clone() for r in refs])
            self.banks[k]=PeakBank(reference,k[0])

    def setup(self,train):
        raw={}
        self.norm={}
        for tag,(s,d,key) in self.view.items():
            prog=self.graphs[s,d]
            bank=self.banks[s,d]
            vals=[]
            for img in train:
                h=prog.run(img)[1]
                q=F.normalize(h.float().view(-1,384),dim=-1)
                val,_,_=bank.choose(bank.whole(q),key)
                vals.append(float(val))
            raw[tag]=np.array(vals)
            self.norm[tag]=(raw[tag].mean(),raw[tag].std())
        self.cuts={k:derive(a,raw)[0] for k,a in self.arms.items()}
        return {k:v.tolist() for k,v in raw.items()}

    def read(self,h,tag):
        s,d,key=self.view[tag]
        bank=self.banks[s,d]
        val,ix,work,rounds=bank.complete(h,key)
        score,i,j=torch.cat([val[None],ix.double()]).cpu().tolist()
        mu,sd=self.norm[tag]
        return dict(raw=score,z=float((score-mu)/sd),ix=[int(i),int(j)],work=work,rd=rounds)

    def display(self,tag,ix,third,h):
        s,d,_=self.view[tag]
        bank=self.banks[s,d]
        q=F.normalize(h.float().view(-1,384),dim=-1)
        cpu_ids=torch.tensor(ix,device="cuda")
        lookup=self.lookups[s]
        # Fixed 336 also re-reads 18 neighbors to keep identical raw feature code.
        values,_=local(bank,q,cpu_ids,lookup)
        mu,sd=self.norm[tag]
        field=(values.cpu().numpy().astype(float)-mu)/sd
        pos=lookup[1].index_select(0,cpu_ids)
        features=F.normalize(third.view(-1,384).index_select(0,pos).float(),dim=-1).half()
        q=local_features("VH",field,None,features.cpu().numpy().astype(float))
        v=quantize(q@self.head[0]+self.head[1])
        center=move(np.array(ix),s//14,v).tolist()
        n=s//14*SUB
        shape=shapes(center,n)
        return center,shape,self.review(center,n,shape)

    def serve(self,img,k,draw):
        a=self.arms[k]
        t=self.cuts[k]
        graph=self.graphs[a.side,a.depth]
        third,early=graph.run(device_rgb(img))
        first=self.read(early,a.first)
        x=first["z"]
        required=a.mode!="only" and need(x,t,a.mode)
        call=bool(draw) if a.route=="draw" else required or a.route in ("full","last")
        report=call and (required or a.route in ("draw","last"))
        second=None
        take=first
        value=x
        if call:
            late=graph.suffix()
            second=self.read(late,a.last)
            value=float(evaluate(x,second["z"],a.mode))
            if report:
                take=second
        flag=bool(value>t)
        center=shape=pixels=None
        if flag:
            center,shape,pixels=self.display(a.last if report else a.first,take["ix"],third,late if report else early)
        return dict(first=first,second=second,called=bool(call),last=bool(report),flag=flag,
                    score=value,cut=float(t),center=center,shape=shape),pixels


def oracle(a,p,raw):
    cut,_,x,z,flag,req=derive(a,raw)
    pred,call,last=choose(a,x,cut,flag,req,ranks(p,len(x))[0])
    assert np.array_equal(np.where(call,z,x)>cut,pred)
    return cut,pred,call,last,np.where(call,z,x)


def verify(out,arr,a,expect,i,raw,pair,where):
    cut,pred,call,last,score=expect
    assert (out["flag"],out["called"],out["last"])==(pred[i],call[i],last[i])
    assert abs(out["score"]-score[i])<2.e-4 and abs(out["cut"]-cut)<2.e-4
    active=a.last if last[i] else a.first
    for tag,key in ((a.first,"first"),(a.last,"second")):
        value=out[key]
        if value is None:
            assert key=="second" and not call[i]
            continue
        assert np.array_equal(value["ix"],pair[tag][i+16])
        assert abs(value["raw"]-raw[tag][i+16])<3.e-6
    if pred[i]:
        assert out["center"]==where[active][i].tolist()
        assert arr.shape==(2048,) and len(np.unique(arr))==2048
        assert arr.max()<1024**2 and arr.min()>=0
        return sha(arr.tobytes())
    assert arr is None and out["center"] is None


def measure(p,arms,graphs,review,job,log,pilot):
    ids,raw,pair,where=data(p,job)
    rows,h,g,refs=groups(p)
    assert ids==[r["id"] for r in rows]
    with np.load(parent_file(read(read(job)["job"])["fit"],p+".models.npz")) as f:
        head=f["VH.weight"],f["VH.bias"]
    reference=[device_rgb(load_rgb(r)) for r in refs]
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    engine,bank=timed(lambda:Pipeline(arms,graphs,review,reference,head))
    rawfit,setup=timed(lambda:engine.setup(train))
    del reference,train
    for k,v in rawfit.items():
        np.testing.assert_allclose(v,raw[k][:16],rtol=0,atol=3.e-6)
    dev=rows[16:36] if pilot else rows[16:]
    images=[load_rgb(r) for r in dev]
    expected={k:oracle(a,p,raw) for k,a in arms.items()}
    base=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=ids,refs=[r["id"] for r in refs],bank=bank,setup=setup,train=rawfit,base=base))
    seen={};count=0
    for phase,keys,idx in cycle(dev,list(arms),p):
        for k in keys:
            a=arms[k]
            draw=expected[k][2] if a.route=="draw" else np.zeros(len(dev),bool)
            for i in idx:
                expired()
                (out,arr),stats=request(lambda img:engine.serve(img,k,draw[i]),images[i])
                try:
                    digest=verify(out,arr,a,expected[k],i,raw,pair,where)
                except AssertionError:
                    print("FAILED",p,k,i,out,flush=True)
                    raise
                assert seen.setdefault((k,i),(out,digest))==(out,digest)
                print(json.dumps(dict(**out,**stats,arm=k,product=p,id=dev[i]["id"],index=i,
                     above_mib=stats["peak_mib"]-base,phase=phase,sha=digest),allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    return count


@torch.inference_mode()
def main():
    from smalltower.encoder import Small
    asset,job=parents()[:2]
    target=int(sys.argv[1])
    pilot="pilot" in sys.argv
    arms=settings(target)
    review=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,load=timed(lambda:Small(asset))
        _,prep=timed(lambda:prepare(tuple(sorted(set(a.side for a in arms.values())))))
        graphs={};cost={}
        for s,d,key in definitions(arms).values():
            if (s,d) in graphs:
                continue
            more=any(a.side==s and a.depth==d and a.mode!="only" for a in arms.values())
            graphs[s,d],cost[f"{s}.{d}"]=timed(lambda:Graph(tower,s,d,more))
        count=sum(measure(p,arms,graphs,review,job,log,pilot) for p in (P[:1] if pilot else P))
    assert count==(50 if pilot else 1072)*len(arms)
    save("summary.json",dict(source=job,asset=asset,arms=list(arms),target=target,pilot=pilot,
        load=load,prep=prep,graphs=cost,review=review.meta,checks=count))

if __name__=="__main__":
    main()

"""D36j. Independent allocation for certain positives, same aligned report inside the band."""
import sys,json
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from common import OUT,save,parent_file,expired,sha
from contrast.score import P
from depthbudget.cache import labels
from depthbudget.dense import evaluate,need
from depthbudget.design import Arm,shapes,ranks
from depthbudget.serve import Pipeline,Graph
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from mapfusion.live import project
from mapfusion.subpixel import move,SUB
from reservoir.adaptive import Adaptive,wide,search
from reviewpath.cpu import Review
from roles.data import load_rgb
from scorecard import parents,read
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.stream import request,cycle
from subpatch.features import quantize
from subpatch.online import local,neighborhoods
from subpatch.service import local_features
from timing import observe

VIEWS={"low":Arm(280,12,"g2"),"fixed11":Arm(784,11,"far32"),"fixed12":Arm(784,12,"far32"),
       "fixed588":Arm(588,12,"far32")}
ARMS=("fixed588","fixed11","fixed12","mixed","high11","far11","near11","draw11","high12","far12","only11")
LOW=VIEWS["low"].first
LAST=VIEWS["fixed12"].first
MID=VIEWS["fixed11"].first


def targets(p,job,source):
    ids,raw,pair,where=labels(job,p)
    _,plan=read(read(source)["source"])["inputs"][:2]
    with np.load(parent_file(read(plan)["coords"],p+".npz")) as f:
        assert f["ids"].tolist()==ids[16:]
        where["mix"]=f["280b12.mix"]
        where["shape"]=f["shape50.old"]
    return ids,raw,pair,where


def standard(raw,k):
    a=np.asarray(raw[k])
    return (a-a[:16].mean())/a[:16].std()


def policies(p,raw,pair,neg=None):
    z={k:standard(raw,k) for k in (v.first for v in VIEWS.values())}
    x=z[LOW][16:]
    far=np.array([wide(*a) for a in pair[LOW][16:]])
    rank=ranks(p,len(x))[0]
    result={}
    for arm in ARMS:
        fixed=arm in VIEWS
        s=z[VIEWS[arm].first] if fixed else evaluate(z[LOW],z[MID if arm=="only11" else LAST],"r15")
        t=max(s[:16])
        if neg is not None:
            t=np.r_[t,np.sort(s[16:][neg])[13:]][:,None]
        flag=s[16:]>t
        req=np.zeros_like(flag) if fixed else need(x,t,"r15")
        active=flag&~req if not fixed else np.zeros_like(flag)
        extra=np.zeros_like(flag)
        if arm in ("high11","high12","only11"):
            extra=active
        elif arm.startswith("far"):
            extra=active&far
        elif arm=="near11":
            extra=active&~far
        elif arm=="draw11":
            order=np.where(active,rank,len(x)+rank).argsort(-1).argsort(-1)
            extra=order<(active&far).sum(-1,keepdims=True)
        if fixed:
            kind=np.full(flag.shape,VIEWS[arm].first)
        elif arm=="only11":
            kind=np.full(flag.shape,MID)
        else:
            kind=np.where(req,"shape",np.where(extra,LAST if arm.endswith("12") else MID,"mix"))
        result[arm]=dict(t=t,flag=flag,req=req,early=active,extra=extra,kind=kind,call=req|extra)
    return result


class EarlyReport(Pipeline):
    present=Adaptive.present

    def setup(self,train):
        self.tab=neighborhoods(20)
        raw=super().setup(train)
        self.threshold={k:float(max(evaluate(standard(raw,LOW),standard(raw,k),"r15"))) for k in (MID,LAST)}
        return raw

    def centers(self,side,ix,field):
        ids=self.lookups[side][1].index_select(0,ix)
        f=F.normalize(self.third.view(-1,384).index_select(0,ids).float(),dim=-1).half()
        z=local_features("VH",field,None,f.cpu().numpy().astype(float))
        return move(ix.cpu().numpy(),side//14,quantize(z@self.head[0]+self.head[1])).tolist()

    def call(self,img,arm,draw=False,hook=None):
        if arm in VIEWS:
            return self.serve(img,arm,False)
        rgb=device_rgb(img)
        self.third,h=self.graphs[280,12].run(rgb)
        src=self.banks[280,12]
        d=src.whole(F.normalize(h.float().view(-1,384),dim=-1))
        val,_,orig=src.choose(d,"g2")
        score,i,j=torch.cat([val[None],orig.double()]).cpu().tolist()
        first=[int(i),int(j)]
        far=wide(*first)
        mu,sd=self.norm[LOW]
        x=(score-mu)/sd
        t=self.threshold[MID if arm=="only11" else LAST]
        req=bool(need(x,t,"r15"))
        early=bool(x-1.5>t)
        flag=bool(x>t)
        extra=False
        center=shape=pixels=None
        report=tail=None
        work=rd=0
        if req or early:
            low=(raster(d,20).double()-mu)/sd
            if early:
                if hook is not None:
                    extra=bool(hook(low,orig,first,far,t,self))
                else:
                    extra=bool(arm in ("high11","high12","only11") or (arm.startswith("far") and far)
                           or (arm=="near11" and not far) or (arm=="draw11" and draw))
        if req and arm!="only11":
            self.third,h=self.graphs[784,12].run(rgb)
            bank=self.banks[784,12]
            q=F.normalize(h.float().view(-1,384),dim=-1)
            lift=project(low.view(20,20),56)
            val,ids,work,rd=search(bank,q,4,self.lookups[784],lift,self.norm[LAST],True)
            tail=torch.cat([val[:,None],ids.double()],dim=1).cpu().tolist()
            flag=bool(.5*(x+tail[0][0])>t)
            if flag:
                report="shape"
                near,pos=local(bank,q,ids[-1],self.lookups[784])
                u,v=self.norm[LAST]
                grid=.5*((near.double()-u)/v+lift.index_select(0,pos).view(2,9))
                center=self.centers(784,ids[-1],grid.cpu().numpy())
        elif req or extra:
            depth=12 if arm.endswith("12") else 11
            self.third,h=self.graphs[784,depth].run(rgb)
            key=MID if depth==11 else LAST
            readout=self.read(h,key)
            work=readout["work"];rd=readout["rd"]
            ix=readout["ix"]
            tail=[[readout["z"],*ix]]
            if req:
                flag=bool(.5*(x+readout["z"])>t)
            if flag:
                report=key
                q=F.normalize(h.float().view(-1,384),dim=-1)
                ids=torch.tensor(ix,device="cuda")
                near,_=local(self.banks[784,depth],q,ids,self.lookups[784])
                u,v=self.norm[key]
                center=self.centers(784,ids,(near.cpu().numpy().astype(float)-u)/v)
        elif early:
            report="mix"
            center,_=self.present(low,orig,first,far,True)
        if flag:
            n=(20 if report=="mix" else 56)*SUB
            shape=shapes(center,n)
            pixels=self.review(center,n,shape)
        return dict(first=first,head=x,far=far,tail=tail,cut=t,req=req,early=early,called=req or extra,
                    extra=extra,flag=flag,work=work,rd=rd,report=report,shape=shape,center=center),pixels


def verify(v,arm,j,raw,pair,where,expected):
    d=expected[arm]
    flag=d["flag"][j]
    assert (v["called"],v["flag"])==(d["call"][j],flag) and abs(v["cut"]-d["t"])<2.e-4
    if arm in VIEWS:
        k=VIEWS[arm].first
        assert v["first"]["ix"]==pair[k][j+16].tolist()
        assert abs(v["first"]["raw"]-raw[k][j+16])<3.e-6
    else:
        assert v["first"]==pair[LOW][j+16].tolist() and v["far"]==wide(*v["first"])
        assert abs(v["head"]-standard(raw,LOW)[j+16])<2.e-4
        assert all(v[k]==d[k][j] for k in ("req","early","extra"))
        assert v["report"]==(d["kind"][j] if flag else None)
        if v["called"]:
            axis=v["req"] and arm!="only11"
            tag=LAST if axis or arm.endswith("12") else MID
            records=v["tail"]
            assert len(records)==(2 if axis else 1)
            assert records[0][1:]==pair[tag][j+16].tolist()
            assert abs(records[0][0]-standard(raw,tag)[j+16])<2.e-4
            scale=len(records)
            assert (v["work"],v["rd"]) in ((64*scale,1),(320*scale,2),(320*scale+3136,3))
        else:
            assert v["tail"] is None and not v["work"] and not v["rd"]
    if flag:
        assert v["center"]==where[d["kind"][j]][j].tolist(),(arm,j,v["center"],where[d["kind"][j]][j])
    else:
        assert v["center"] is None


def measure(p,job,source,graphs,review,pilot,log):
    ids,raw,pair,where=targets(p,job,source)
    rows,_,_,refs=groups(p)
    assert ids==[r["id"] for r in rows]
    with np.load(parent_file(read(read(job)["job"])["fit"],p+".models.npz")) as f:
        head=f["VH.weight"],f["VH.bias"]
    keys=[device_rgb(load_rgb(r)) for r in refs]
    fit=[device_rgb(load_rgb(r)) for r in rows[:16]]
    engine,bank=timed(lambda:EarlyReport(VIEWS,graphs,review,keys,head))
    vals,setup=timed(lambda:engine.setup(fit))
    del keys,fit
    for k,v in vals.items():
        np.testing.assert_allclose(v,raw[k][:16],rtol=0,atol=3.e-6)
    dev=rows[16:36] if pilot else rows[16:]
    images=[load_rgb(r) for r in dev]
    expected=policies(p,raw,pair)
    base=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=ids,train=vals,refs=[r["id"] for r in refs],bank=bank,setup=setup,base=base))
    seen={};count=0
    for phase,order,idx in cycle(dev,ARMS,p):
        for arm in order:
            for i in idx:
                expired()
                draw=expected[arm]["extra"][i] if arm=="draw11" else False
                (v,arr),stats=request(lambda img:engine.call(img,arm,draw),images[i])
                verify(v,arm,i,raw,pair,where,expected)
                assert (arr is not None)==v["flag"]
                v["sha"]=sha(arr.tobytes()) if arr is not None else None
                assert seen.setdefault((arm,i),v)==v
                print(json.dumps(dict(**v,**stats,arm=arm,phase=phase,product=p,index=i,id=dev[i]["id"],
                                above_mib=stats["peak_mib"]-base),allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    return count


@torch.inference_mode()
def main():
    asset,job,source=parents()[:3]
    pilot="pilot" in sys.argv
    review=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,load=timed(lambda:Small(asset))
        _,prep=timed(lambda:prepare((280,588,784)))
        graphs,make=timed(lambda:{(a.side,a.depth):Graph(t,a.side,a.depth,False) for a in VIEWS.values()})
        n=sum(measure(p,job,source,graphs,review,pilot,log) for p in (P[:1] if pilot else P))
    assert n==len(ARMS)*(50 if pilot else 1072)
    save("summary.json",dict(source=job,anchor=source,asset=asset,pilot=pilot,arms=ARMS,checks=n,
                             load=load,prep=prep,graphs=make,review=review.meta))

if __name__=="__main__":
    main()

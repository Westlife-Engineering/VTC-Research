"""DINO47b. Twin reads share a single B11 state. Later calls cannot consult a previous image."""
import json,sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from accelerated.static import Capture
from common import OUT,expired,parent_file,save,sha
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from fastpixels.probe import runtime
from mapfusion.subpixel import move,SUB
from mergeheads.cross import pairs,name,centered
from reexpand.core import apply
from reexpand.dense import head
from reexpand.service import Service
from reexpand.stage import Stage,programs,Route
from reviewpath.cpu import Review
from reviewpath.live import style
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.encoder import Small
from smalltower.service import upload
from smalltower.stream import cycle,request
from subpatch.features import quantize
from subpatch.online import local
from subpatch.service import local_features
from timing import observe


def choices():
    out={"s588.b12":("single",Route(588,12),Route(588,12))}
    for key,x,y in pairs():
        if key=="native" or key.startswith("mean392."):
            out[x.name]=("single",x,x)
            out[y.name]=("single",y,y)
            for s in ("12","avg"):
                out[name(key,s,"11",x,y)]=(s,x,y)
    assert len(out)==12
    return out


class Twin(Stage):
    """Save B11 before final normalization. Deferred capture reads this request's static buffers."""
    def __init__(self,tower,r):
        super().__init__(tower,r)
        self.extra=Capture(self.earlier,torch.cuda.Stream())

    def encode(self,pixels):
        r=self.route
        t=self.tower
        net=t.network
        x=apply(net,net.embeddings(t.normalize(pixels)),0,3)
        third=t.tap(x,784)
        if not r.begin:
            a=apply(net,x,3,11)
            fine=x.new_empty(0,dtype=torch.int64)
            state=(a,)
            z=apply(net,a,11,12)
        elif r.end==11:
            a,fine=self.compress(x,third)
            state=(a,)
            z=apply(net,a,11,12)
        else:
            assert r.end==12 and r.rep=="mean" and r.weight=="none"
            d=torch.bmm(F.normalize(third.float(),dim=-1),self.early.transpose(1,2)).view(784,4,8,4)
            d.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
            fine,outer,phase=self.layout.indices((1-d.amax((2,3))).amax(1))
            x,archive=self.layout.fold(x,fine,outer,phase)
            a=apply(net,x,3,11)
            state=(a,archive,outer)
            z=self.layout.unfold(apply(net,a,11,12),archive,fine,outer)
        return t.tap(z,784),third,fine,state

    def earlier(self):
        _,_,fine,state=self.capture.out
        x=state[0]
        if len(state)>1:
            x=self.layout.unfold(x,state[1],fine,state[2])
        return self.tower.tap(x,784)


def match(single,twins,refs,train,tests):
    count=0
    for r,twin in twins.items():
        first=Route(784,11,3,11,r.k,r.rep) if r.begin else Route(784,11)
        stages=[single[r],single[first]]
        if r.begin:
            twin.early.copy_(single[r].early)
            assert torch.equal(twin.early,single[first].early)
        for j,rgb in enumerate(refs+train+tests):
            if r.begin and j<8:
                for u in [*stages,twin]:
                    u.exclude[j]=True
            z,h,f,_=upload(twin,rgb)
            a=twin.extra()
            for query,v in zip(stages,(z,a),strict=True):
                raw,b,k=upload(query,rgb)
                assert torch.equal(raw,v) and torch.equal(h,b) and torch.equal(f,k)
            if r.begin and j<8:
                for u in [*stages,twin]:
                    u.exclude[j]=False
            count+=1
    return count


def load_gold(source,p,rows,h,refs):
    meta=read(source,p+".json")
    assert meta["ids"]==[r["id"] for r in rows+h] and meta["refs"]==[r["id"] for r in refs]
    routes={y for mode,x,y in choices().values() if mode=="single"}
    with np.load(parent_file(source,p+".npz")) as f:
        return {r:tuple(f[r.name+"."+key] for key in ("s","ix","point","near","third","support")) for r in routes}


def combine(x,y):
    return (centered(x)+centered(y))*.5


def check(v,gold,key,i):
    mode,x,y=choices()[key]
    sy=gold[y][0]
    sx,ix,loc,near,third,_=gold[x]
    j=i+16
    s=combine(sx,sy) if mode=="avg" else sy
    assert v["score"]==s[j] and v["cut"]==s[:16].max()
    assert v["flag"]==bool(s[j]>s[:16].max())
    assert v["end_score"]==sy[j] and v["end_ix"]==gold[y][1][j].tolist()
    get=mode=="avg" or (mode=="12" and v["flag"])
    assert v["called"]==get
    if get:
        assert v["earlier_score"]==sx[j] and v["earlier_ix"]==ix[j].tolist()
    else:
        assert v["earlier_score"] is None and v["earlier_ix"] is None
    assert v["ix"]==(ix[j].tolist() if get else v["end_ix"])
    if v["flag"]:
        assert v["center"]==loc[j].tolist() and v["style"]==style(v["center"],x.side//14*SUB,"inverse")
        assert v["neighborhood"]==sha(near[j].tobytes()) and v["tap"]==sha(third[j].tobytes())
        assert v["digest"]
    else:
        assert all(v[a] is None for a in ("center","style","neighborhood","tap","digest"))


class Multi(Service):
    def setup(self,raw,twins):
        self.twins=twins
        self.rules=choices()
        self.avg_cut={y:float(combine(np.array(raw[x.name]),np.array(raw[y.name])).max())
                     for mode,x,y in self.rules.values() if mode=="avg"}

    def query(self,z,r):
        value,ids,work,rounds=self.banks[r][0].complete(z,"far32")
        score,i,j=torch.cat((value[None],ids.double())).cpu().tolist()
        return score,[int(i),int(j)],ids,work,rounds

    def call(self,img,key):
        mode,x,y=self.rules[key]
        if mode=="single":
            v,p,a,b=self(img,y)
            v.update(end_score=v["score"],end_ix=v["ix"],earlier_score=None,earlier_ix=None,
                     end_rounds=v["rounds"],earlier_rounds=0,reads=1)
            return v,p,a,b
        twin=self.twins[y]
        z,h,_,_=upload(twin,device_rgb(img))
        sy,jy,_,work,rounds=self.query(z,y)
        mu,sd,_=self.norm[x]
        m,d,cut=self.norm[y]
        call=mode=="avg" or sy>cut
        sx=jx=None
        extra=0
        if call:
            a=twin.extra()
            sx,jx,ids,w,extra=self.query(a,x)
            work+=w
        if mode=="avg":
            score=.5*((sx-mu)/sd+(sy-m)/d)
            cut=self.avg_cut[y]
        else:
            score=sy
        flag=score>cut
        point=shape=pixels=near=t=None
        if flag:
            assert call
            tab=self.tab[784]
            q=F.normalize(a.float().view(-1,384),dim=1)
            near=local(self.banks[x][0],q,ids,tab)[0].cpu().numpy()
            work+=18
            pos=tab[1].index_select(0,ids)
            t=F.normalize(h.view(-1,384).index_select(0,pos).float(),dim=1).half().cpu().numpy()
            features=local_features("VH",(near.astype(float)-mu)/sd,None,t.astype(float))
            delta=quantize(features@self.head[0]+self.head[1])
            point=move(np.array(jx),56,delta).tolist()
            shape=style(point,56*SUB,"inverse")
            pixels=self.review(point,56*SUB,shape)
        costs=self.cost[y]
        tile=self.banks[y][0].step
        reads=1+int(call)
        lookup=8*3136*(work+4*tile**2*reads)
        return dict(flag=flag,score=score,ix=jx if call else jy,cut=cut,side=784,center=point,style=shape,
                    called=call,size=8,rounds=rounds+extra,end_rounds=rounds,earlier_rounds=extra,work=work,tile=tile,
                    full=rounds==3 or extra==3,dots=lookup+costs["early"],lookup=lookup,end_score=sy,end_ix=jy,
                    earlier_score=sx,earlier_ix=jx,reads=reads,**costs),pixels,near,t


def benchmark(p,source,fit,stages,taps,twins,review,probe,log):
    rows,h,_,refs=groups(p)
    gold=load_gold(source,p,rows,h,refs)
    support=[device_rgb(load_rgb(r)) for r in refs]
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    service,init=timed(lambda:Multi(stages,taps,support,head(fit,p),review))
    data,cost=timed(lambda:service.fit(train))
    service.setup(data,twins)
    for r,a in gold.items():
        np.testing.assert_array_equal(data[r.name],a[0][:16])
        np.testing.assert_array_equal(service.banks[r][1].cpu().numpy(),a[-1])
    dev=rows[16:26] if probe else rows[16:]
    images=[load_rgb(r) for r in dev]
    checks=match(stages,twins,support,train,[device_rgb(img) for img in images[:10]])
    del support,train
    mem=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=[r["id"] for r in dev],train=[r["id"] for r in rows[:16]],refs=[r["id"] for r in refs],
         build=init,fit=cost,resident_mib=mem,setup=data,checks=checks))
    seen={};outputs={};count=0
    for phase,keys,order in cycle(dev,tuple(choices()),p):
        for key in keys:
            for i in order:
                expired()
                (v,pixels,near,third),latency=request(lambda img:service.call(img,key),images[i])
                digest=nb=tap=None
                if v["flag"]:
                    assert pixels.shape==(2048,) and pixels.dtype==np.int32
                    digest=sha(pixels.tobytes())
                    outputs.setdefault(digest,pixels)
                    nb=sha(near.tobytes())
                    tap=sha(third.tobytes())
                v.update(digest=digest,neighborhood=nb,tap=tap)
                check(v,gold,key,i)
                assert seen.setdefault((key,i),v)==v
                print(json.dumps(dict(product=p,id=dev[i]["id"],arm=key,index=i,phase=phase,**v,**latency,
                                above_mib=latency["peak_mib"]-mem),allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    assert len(seen)==len(dev)*len(choices())
    keys=sorted(outputs)
    save(p+".outputs.json",dict(digests=keys))
    np.save(OUT/(p+".outputs.npy"),np.stack([outputs[k] for k in keys]) if keys else np.empty((0,2048),np.int32))
    return count


@torch.inference_mode()
def main():
    source=parents()[0]
    probe="probe" in sys.argv
    info=read(source)
    assert info["fold"]==0 and not info["probe"]
    routes=[y for mode,x,y in choices().values() if mode=="single"]
    products=P[:1] if probe else P
    engine=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(info["asset"]))
        _,resize=timed(lambda:prepare([588,784]))
        (stages,taps),prep=timed(lambda:programs(t,routes))
        twins,more=timed(lambda:{y:Twin(t,y) for mode,x,y in choices().values() if mode=="avg"})
        total=sum(benchmark(p,source,info["fit"],stages,taps,twins,engine,probe,log) for p in products)
    assert total==(30 if probe else 1072)*len(choices())
    save("summary.json",dict(source=source,inputs=parents(),probe=probe,products=products,
          keys=list(choices()),compiler=engine.meta,programs=prep,extra=more,resize=resize,model=init,
          env=runtime(),events=total,batch=1,warm=10,
          boundary="PIL RGB to host alarm plus positive ordered int32[2048], excluding logs and IO."))


if __name__=="__main__":
    main()

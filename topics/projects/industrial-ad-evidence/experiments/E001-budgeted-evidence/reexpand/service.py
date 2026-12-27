"""DINO37e/f live. One RGB request to an alarm and positive int32[2048]."""
import sys,json
from dataclasses import asdict
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from common import OUT,expired,save,parent_file,sha
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from fastpixels.probe import runtime
from mapfusion.subpixel import move,SUB
from reexpand.dense import head
from reexpand.stage import Route,programs,build
from reviewpath.cpu import Review
from reviewpath.live import style
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.encoder import Small
from smalltower.service import upload
from smalltower.stream import cycle,request
from subpatch.features import quantize
from subpatch.online import grid,local
from subpatch.service import local_features
from timing import observe


def index(jobs):
    choices={}
    for run in jobs:
        cfg=read(run)
        assert not cfg["probe"]
        for name,obj in cfg["routes"].items():
            route=Route(**obj)
            assert name==route.name
            choices.setdefault(route,run)
    return choices


def truth(p,choices,ids,refids):
    data={}
    for job in dict.fromkeys(choices.values()):
        cfg=read(job,p+".json")
        assert cfg["ids"]==ids and cfg["refs"]==refids
        with np.load(parent_file(job,p+".npz")) as f:
            for r,source in choices.items():
                if source==job:
                    data[r.name]=tuple(f[r.name+"."+a] for a in ("score","ix","point","near","third","refs"))
    return data


class Service:
    def __init__(self,stages,taps,refs,head,review):
        self.stages=stages
        self.banks=build(stages,taps,refs)
        self.head=head
        self.review=review
        self.tab={r.side:grid(r.side) for r in stages}
        self.norm={}
        self.cost={r:dict(queries=(r.side//14)**2,
                    early=3136*32 if r.begin else 0,layer_positions=r.depth_cost,
                    attention_pairs=r.attention_cost) for r in stages}

    def fit(self,train):
        data={}
        for r,stage in self.stages.items():
            expired()
            values=[]
            bank=self.banks[r][0]
            for rgb in train:
                x=upload(stage,rgb)[0]
                d=bank.whole(F.normalize(x.float().view(-1,384),dim=1))
                raw=bank.choose(d,"far32")[0]
                values.append(float(raw))
            t=np.array(values)
            assert len(t)==16 and np.isfinite(t).all() and t.std()>1.e-8
            self.norm[r]=float(t.mean()),float(t.std()),float(t.max())
            data[r.name]=values
        return data

    def __call__(self,image,r):
        z,h3,_=upload(self.stages[r],device_rgb(image))
        return self.report(z,h3,r)

    def report(self,z,h3,r):
        bank=self.banks[r][0]
        dense=None
        if r.side==504:
            dense=bank.whole(F.normalize(z.float().view(-1,384),dim=1))
            value,_,ids=bank.choose(dense,"far32")
            work,rounds=len(dense),1
        else:
            value,ids,work,rounds=bank.complete(z,"far32")
        score,i,j=torch.cat((value[None],ids.double())).cpu().tolist()
        mu,sd,cut=self.norm[r]
        flag=score>cut
        point=shape=pixels=near=t=None
        if flag:
            tab=self.tab[r.side]
            if dense is None:
                q=F.normalize(z.float().view(-1,384),dim=1)
                near=local(bank,q,ids,tab)[0].cpu().numpy()
                work+=18
            else:
                near=dense[tab[1][tab[0][ids]]].cpu().numpy()
            pos=tab[1].index_select(0,ids)
            t=F.normalize(h3.view(-1,384).index_select(0,pos).float(),dim=1).half().cpu().numpy()
            x=local_features("VH",(near.astype(float)-mu)/sd,None,t.astype(float))
            delta=quantize(x@self.head[0]+self.head[1])
            point=move(np.array((int(i),int(j))),r.side//14,delta).tolist()
            n=r.side//14*SUB
            shape=style(point,n,"inverse")
            pixels=self.review(point,n,shape)
        costs=self.cost[r]
        tile=bank.step if dense is None else 0
        lookup=8*costs["queries"]*(work+4*tile**2)
        out=dict(flag=flag,score=score,ix=[int(i),int(j)],cut=cut,side=r.side,center=point,
               style=shape,called=False,size=8,rounds=rounds,work=work,tile=tile,
               full=dense is not None or rounds==3,dots=lookup+costs["early"],lookup=lookup,**costs)
        return out,pixels,near,t


def verify(v,raw,i):
    s,ix,loc,near,third,_=raw
    j=i+16
    assert v["score"]==s[j] and v["cut"]==max(s[:16]) and v["ix"]==ix[j].tolist(),(i,v,s[j],ix[j])
    assert v["flag"]==(s[j]>v["cut"])
    if v["flag"]:
        assert v["center"]==loc[j].tolist()
        assert v["neighborhood"]==sha(near[j].tobytes()) and v["tap"]==sha(third[j].tobytes())
        assert v["style"]==style(v["center"],v["side"]//14*SUB,"inverse") and v["digest"]
    else:
        assert all(v[k] is None for k in ("center","style","neighborhood","tap","digest"))


def benchmark(p,choices,stages,taps,fit,review,probe,log,reader=truth,factory=Service,schedule=cycle):
    rows,h,_,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    refids=[r["id"] for r in refs]
    expected=reader(p,choices,ids,refids)
    w=head(fit,p)
    support=[device_rgb(load_rgb(r)) for r in refs]
    normal=[device_rgb(load_rgb(r)) for r in rows[:16]]
    service,init=timed(lambda:factory(stages,taps,support,w,review))
    fitted,cost=timed(lambda:service.fit(normal))
    options={r.name:r for r in choices}
    for name,r in options.items():
        np.testing.assert_array_equal(fitted[name],expected[name][0][:16])
        np.testing.assert_array_equal(service.banks[r][1].cpu().numpy(),expected[name][-1])
    del support,normal
    dev=rows[16:26] if probe else rows[16:]
    images=[load_rgb(r) for r in dev]
    mem=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=[r["id"] for r in dev],train=ids[:16],refs=refids,build=init,fit=cost,
                         resident_mib=mem,setup=fitted))
    seen={};outputs={};count=0
    for phase,keys,order in schedule(dev,tuple(options),p):
        for name in keys:
            r=options[name]
            for i in order:
                expired()
                (v,pixels,near,third),latency=request(lambda img:service(img,r),images[i])
                digest=nb=tap=None
                if v["flag"]:
                    assert pixels.shape==(2048,) and pixels.dtype==np.int32
                    digest=sha(pixels.tobytes())
                    outputs.setdefault(digest,pixels)
                    nb=sha(near.tobytes())
                    tap=sha(third.tobytes())
                v.update(digest=digest,neighborhood=nb,tap=tap)
                verify(v,expected[name],i)
                assert seen.setdefault((name,i),v)==v
                evt=dict(product=p,id=dev[i]["id"],arm=name,index=i,phase=phase,**v,**latency,
                         above_mib=latency["peak_mib"]-mem)
                print(json.dumps(evt,allow_nan=False),file=log)
                count+=1
            if schedule is cycle:
                log.flush()
        if schedule is cycle or count%1000<len(keys):
            print(p,phase,count,flush=True)
    log.flush()
    assert len(seen)==len(dev)*len(options)
    keys=sorted(outputs)
    save(p+".outputs.json",dict(digests=keys))
    np.save(OUT/(p+".outputs.npy"),np.stack([outputs[k] for k in keys]) if keys else np.empty((0,2048),np.int32))
    return count


@torch.inference_mode()
def main():
    probe="probe" in sys.argv
    jobs=parents()[:int(sys.argv[1])]
    source=read(jobs[0])
    fit,asset=source["fit"],source["asset"]
    assert all((read(j)["fit"],read(j)["asset"])==(fit,asset) for j in jobs)
    choices=index(jobs)
    products=P[:1] if probe else P
    engine=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(asset))
        _,resize=timed(lambda:prepare(sorted({r.side for r in choices})))
        (stages,taps),prep=timed(lambda:programs(t,choices))
        total=sum(benchmark(p,choices,stages,taps,fit,engine,probe,log) for p in products)
    assert total==len(choices)*(30 if probe else 1072)
    save("summary.json",dict(jobs=jobs,asset=asset,fit=fit,probe=probe,products=products,
         keys=[r.name for r in choices],routes={r.name:asdict(r) for r in choices},compiler=engine.meta,
         programs=prep,resize=resize,model=init,env=runtime(),events=total,batch=1,warm=10,
         boundary="PIL RGB to host alarm and positive 2048 ordered pixel ids. Excludes logging and IO."))


if __name__=="__main__":
    main()

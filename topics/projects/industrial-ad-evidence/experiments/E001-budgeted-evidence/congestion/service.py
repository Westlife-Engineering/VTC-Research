"""D32c. Online feedback at B1. All six products share the same vision program."""
import json,sys
from time import perf_counter_ns as clock,sleep,time
import numpy as np
import torch
from common import OUT,expired,parent_file,read_jsonl,save
from scorecard import read,parents
from accelerated.bench import timed
from fastpixels import prepare,device_rgb
from evidence.verify import groups
from roles.data import load_rgb
from smalltower.encoder import Small
from smalltower.check_peaks import Several
from smalltower.peaks import raster
from subpatch.service import Geometric,Early,models
from subpatch.online import SIZES,local
from timing import observe
from flow.simulate import P
from congestion.schedule import BASE,eligible,accept,match

GAP=14
LIMIT=50.
FIX="588b12.old.all"
MS=1000000
TEMPLATE=("noFeedback","first",FIX)
LIVE=("feedback","noFeedback","r10",FIX,"shuffle")


class Service(Geometric):
    def serve(self,image,mode,wait,offline=False):
        if mode==FIX:
            return self.call(image,"588b12.VH")
        self.method="VH"
        self.programs=self.modes[True]
        rgb=device_rgb(image)
        x,pair,dist=self.begin(rgb)
        t=self.cut["mean.bound"]
        need=eligible(x,t)
        if mode=="feedback":
            use=accept(wait,LIMIT)
        elif mode=="r10":
            use=eligible(x,t,1.)
        elif mode=="shuffle":
            use=offline
        else:
            assert mode in ("noFeedback","first")
            use=mode=="noFeedback"
        flag=x>t
        app=bool(use and need)
        out=dict(head=x,cut=t,called=app,required=need,work=0,rounds=0,extra=0)
        ix=pair
        side=280
        if app:
            tail,work,rd=self.read(rgb,dist,("high","shape50"))
            score=min(x+1.5,max(x-1.5,.5*(x+tail["high"][0])))
            flag=score>t
            ix=tail["shape50"][1]
            side=784
            out.update(tail=tail,work=work,rounds=rd,score=score)
        center=None
        if flag:
            i=torch.tensor(ix,device="cuda")
            tab=self.lookups[side]
            low=raster(dist,20)
            if app:
                high,ids=local(self.b,self.current,i,tab)
                samples=low.index_select(0,self.lo.index_select(0,ids))
                z=.5*self.normalize(samples,280).view(2,9)+.5*self.normalize(high,784)
                out["extra"]=18
            else:
                z=self.normalize(low[tab[0].index_select(0,i)],280)
            center=self.locate(ix,side//14,z.cpu().numpy())
        return dict(**out,first=pair,flag=flag,ix=ix,side=side,center=center)


def setup(p,programs,job,cheap):
    rows,h,_,refs=groups(p)
    assert read(job,p+".json")["ids"]==[r["id"] for r in rows+h]
    images={r["id"]:load_rgb(r) for r in rows[16:]}
    params=models(read(job)["fit"],cheap,p)
    ref=[device_rgb(load_rgb(r)) for r in refs]
    tr=[device_rgb(load_rgb(r)) for r in rows[:16]]
    engine,build=timed(lambda:Service(programs,ref,params))
    cfg,fit=timed(lambda:engine.fit_all(tr))
    save(p+".json",dict(product=p,ids=list(images),build=build,fit=fit,setup=cfg,
              train=[r["id"] for r in rows[:16]],refs=[r["id"] for r in refs]))
    return engine,images


def execute(order,requests,mode,gap,forced):
    torch.cuda.synchronize()
    wall=time()
    started=clock()+2*MS
    records=[]
    for j,i in enumerate(order):
        if j%500==0:
            expired()
        due=started+j*gap*MS
        while (left:=due-clock())>0:
            sleep(left*1.e-9)
        t=clock()
        service,img=requests[i]
        wait=(t-due)/MS
        v=service.serve(img,mode,wait,bool(forced[j]))
        torch.cuda.synchronize()
        u=clock()
        records.append((int(i),t-started,u-started,v))
    return records,wall


def expected(cfg,seq,keys,products):
    run=cfg["run"]
    rows=read_jsonl(parent_file(run,"latency.jsonl"))
    src={(r["arm"],r["id"],r["phase"]):r for r in rows if r["arm"] in (BASE,FIX) and r["phase"]!="warm"}
    pos={}
    for p in products:
        with np.load(parent_file(read(run)["frozen"],p+".npz")) as f:
            pos.update(zip(f["ids"].tolist(),f["280b12.old"].tolist(),strict=True))
    out={}
    for i,(uid,phase) in enumerate(keys):
        if uid not in pos:
            continue
        for name,base in (("noFeedback",BASE),("first",BASE),(FIX,FIX)):
            actual=src[base,uid,phase]
            fields=("work","rounds","extra","called","cut","side","flag","ix","center")
            fields+=("score",) if base==FIX else ("head","first","required")
            q={k:actual[k] for k in fields}
            if base==BASE and q["called"]:
                if name=="first":
                    flag=q["head"]>q["cut"]
                    q.update(work=0,rounds=0,extra=0,called=False,side=280,flag=flag,
                             ix=q["first"],center=pos[uid] if flag else None)
                else:
                    q.update(score=actual["score"],tail=actual["tail"])
            out[i,name]=q
    return out


def save_rows(oracle,log,rows,wall,phase,mode):
    for i,t,u,v in rows:
        name=FIX if mode==FIX else ("noFeedback" if v["called"] else "first")
        clean=json.loads(json.dumps(v,allow_nan=False))
        assert clean==oracle[i,name],(i,clean,oracle[i,name])
        print(json.dumps(dict(i=i,start=t,end=u,phase=phase,wall=wall,arm=mode,obs=v),allow_nan=False),file=log)
    log.flush()
    print(phase,mode,len(rows),flush=True)


@torch.inference_mode()
def main():
    freeze,job=parents()[:2]
    cfg=read(freeze)
    src=read(cfg["run"])
    keys=read(freeze,"order.json")["keys"]
    pilot="pilot" in sys.argv
    products=P[:1] if pilot else P
    assert read(job)["source"]==freeze
    with np.load(parent_file(freeze,"service.npz")) as f:
        need=f["required"];product=f["product"]
    with np.load(parent_file(cfg["seq"],"orders.npz")) as f:
        arrivals={k:f[k][0].astype(int) for k in ("dev_log","one_1000")}
    if pilot:
        arrivals={"pilot":np.arange(32)}
    else:
        arrivals["dev_repeat"]=arrivals["dev_log"]
    template=arrivals["pilot" if pilot else "dev_log"]
    oracle=expected(cfg,arrivals,keys,products)
    count=0
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,t=timed(lambda:Small(src["asset"]))
        _,pix=timed(lambda:prepare(SIZES))
        programs={False:{},True:{}}
        for side in SIZES:
            programs[False][side]=Several(tower,side,(12,))
            programs[True][side]=Early(tower,side)
        services=[setup(p,programs,src["job"],src["cheap"]) for p in products]
        requests=[(services[p][0],services[p][1][uid]) if p<len(products) else None
                    for (uid,_),p in zip(keys,product,strict=True)]
        resident=torch.cuda.memory_allocated()/2**20
        torch.cuda.reset_peak_memory_stats()
        for p in range(len(products)):
            for mode in TEMPLATE:
                idx=np.flatnonzero(product==p)[:10]
                rows,wall=execute(idx,requests,mode,0,np.zeros(len(idx)))
                save_rows(oracle,log,rows,wall,"warm",mode)
                count+=len(rows)
        for mode in TEMPLATE:
            rows,wall=execute(template,requests,mode,0,np.zeros(len(template)))
            save_rows(oracle,log,rows,wall,"template",mode)
            count+=len(rows)
        for k,order in arrivals.items():
            forced=np.zeros(len(order),bool)
            modes={"one_1000":("r10","feedback","shuffle",FIX,"noFeedback"),
                   "dev_repeat":(FIX,"r10","noFeedback","feedback","shuffle")}.get(k,LIVE)
            for name in modes:
                rows,wall=execute(order,requests,name,GAP,forced)
                save_rows(oracle,log,rows,wall,k,name)
                if name=="feedback":
                    call=np.array([r[3]["called"] for r in rows])
                    noise=np.random.default_rng(32174).random((1,len(order)))
                    forced=match(call[None],need[order][None],product[order][None],noise)[0]
                count+=len(rows)
        if not pilot:
            for mode in reversed(TEMPLATE):
                rows,wall=execute(template,requests,mode,0,np.zeros(len(template)))
                save_rows(oracle,log,rows,wall,"template_post",mode)
                count+=len(rows)
        peak=torch.cuda.max_memory_allocated()/2**20
    assert count==(286 if pilot else 46372),count
    save("summary.json",dict(source=freeze,pilot=pilot,load=t,pixels=pix,template=TEMPLATE,arms=LIVE,
             gap=GAP,limit=LIMIT,checks=count,resident=resident,peak=peak,streams=list(arrivals)))
if __name__=="__main__":
    main()

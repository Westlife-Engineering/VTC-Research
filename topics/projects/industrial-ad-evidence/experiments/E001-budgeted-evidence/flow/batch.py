"""DINO22a. Measure paired, already present same-product requests, not queueing."""
import json

import numpy as np
import torch
import torch.nn.functional as F

from accelerated.bench import timed
from accelerated.static import Capture
from common import OUT, expired, parent_file, read_jsonl, save
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb, prepare, resize
from roles.data import load_rgb
from scorecard import read, parents, table
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.service import combine, need
from smalltower.stream import request
from smalltower.views import Forward, design
from timing import observe, stat

NAME = "280b12.784b12f.r15.need"
ARM = design()[NAME]
SEED = 221042


class Double:
    """One SDPA batch, two independent streams of patch descriptors."""
    def __init__(self,tower,side):
        self.tower = tower
        self.side = side
        self.rgb = torch.zeros((2,side,side,3),dtype=torch.uint8,device="cuda")
        self.graph = Capture(self.encode,torch.cuda.Stream())

    def encode(self):
        net = self.tower.network
        pixels = self.tower.table[self.rgb.long()+self.tower.offset].permute(0,3,1,2).contiguous()
        x = net.embeddings(pixels)
        for layer in net.encoder.layer:
            x = layer(x)[0]
        z = net.layernorm(x)[:,1:]
        g = self.side//28
        return z.view(2,g,2,g,2,384).permute(0,1,3,2,4,5).reshape(2,g*g,4,384)

    def query(self,images,rt,v):
        for target,rgb in zip(self.rgb,images,strict=True):
            target.copy_(resize(rgb,self.side))
        features = self.graph()
        bank = rt.stage[v][1][12]
        if bank.step or getattr(self,"split",False):
            # Keep the original per-item bound, prefixes and stopping checks.
            ans = [bank.complete(z,v.method) for z in features]
        else:
            d = bank.whole(F.normalize(features.float().view(-1,384),dim=-1)).view(2,-1)
            ans = []
            for dx in d:
                s,_,pair = bank.choose(dx,v.method)
                ans.append((s,pair,len(dx),1))
        out = torch.stack([torch.cat((s[None],idx.double())) for s,idx,_,_ in ans]).cpu().tolist()
        mu,sd = (rt.fit[v][k][0] for k in ("mu","sd"))
        return [((raw-mu)/sd,[raw],[[int(i),int(j)]],[work],[steps])
                for (raw,i,j),(_,_,work,steps) in zip(out,ans,strict=True)]


def pair_score(two,rt,ims):
    rgb = [device_rgb(im) for im in ims]
    heads = two[280].query(rgb,rt,ARM.x)
    t = rt.cut[NAME]
    obs = [[x] for x in heads]
    alerts = [x[0]>t for x in heads]
    ids = [i for i,x in enumerate(heads) if need(x[0],t,ARM.op)]
    if ids:
        tails = two[784].query(rgb,rt,ARM.y) if len(ids)==2 else [rt.score_view(ARM.y,rgb[ids[0]])]
        for i,y in zip(ids,tails,strict=True):
            obs[i].append(y)
            alerts[i] = combine(heads[i][0],y[0],ARM.op)>t
    return list(zip(alerts,obs,strict=True))


def diff(new,old):
    flag,obs = new
    prev = old["obs"]
    return dict(gate=(len(obs)!=len(prev)),alert=(flag!=old["alert"]),
                raw=max(abs(a[1][0]-b[1][0]) for a,b in zip(obs,prev)),
                z=max(abs(a[0]-b[0]) for a,b in zip(obs,prev)),
                peaks=any(a[2]!=b[2] for a,b in zip(obs,prev)),
                work=any(a[3:]!=tuple(b[3:]) for a,b in zip(obs,prev)))


def rings(p,dev):
    rng = np.random.default_rng(SEED+P.index(p))
    y = np.asarray([r["label"] for r in dev])
    yield "dev",list(range(len(y)))
    for count in (1,5):
        neg = rng.choice(np.flatnonzero(y==0),size=100-count)
        pos = rng.choice(np.flatnonzero(y==1),size=count)
        yield str(count),rng.permutation(np.r_[neg,pos]).tolist()


def serve(p,old,programs,two,ref,log,rows_out):
    rows,_,_,refs = groups(p)
    dev = rows[16:]
    ids = [v["id"] for v in dev]
    assert ref["ids"]==ids
    assert ref["references"]==[r["id"] for r in refs] and ref["train"]==[r["id"] for r in rows[:16]]
    rt = Forward(programs,[device_rgb(load_rgb(r)) for r in refs],
                  [device_rgb(load_rgb(r)) for r in rows[:16]],{NAME:ARM})
    imgs = [load_rgb(r) for r in dev]
    drift = max(abs(a[0]-b[0]) for v in (ARM.x,ARM.y)
                for a,b in zip(rt.fit[v]["raw"],ref["fit"][v.name]["raw"],strict=True))
    save(p+".json",dict(ids=ids,train=ref["train"],references=ref["references"],cut=rt.cut[NAME],
         delta_cut=rt.cut[NAME]-ref["cut"][NAME],delta_fit=drift,fit={v.name:d for v,d in rt.fit.items()}))
    assert drift==0 and rt.cut[NAME]==ref["cut"][NAME]
    single = lambda im:rt.score(im,NAME,ARM)
    double = lambda ims:pair_score(two,rt,ims)
    resident = torch.cuda.memory_allocated()/2**20
    for case,ix in rings(p,dev):
        for phase in ("warm","forward","reverse"):
            if case!="dev" and phase=="warm":
                continue
            order = ix[::-1] if phase=="reverse" else ix
            samples = []
            for j in range(10 if phase=="warm" else len(order)):
                if not j%10:
                    expired()
                ai,bi = order[j],order[(j+1)%len(order)]
                batch = [imgs[ai],imgs[bi]]
                two_first = (phase=="reverse")^(j%2==1)
                if two_first:
                    b,st = request(double,batch)
                singles = [request(single,im) for im in batch]
                if not two_first:
                    b,st = request(double,batch)
                pair = [ids[ai],ids[bi]]
                base = [old[k] for k in pair]
                a = [item[0] for item in singles]
                diffs = [[diff(ans,prior) for ans,prior in zip(method,base,strict=True)] for method in (a,b)]
                stats = [item[1] for item in singles]
                row = dict(product=p,case=case,phase=phase,j=j,i=ai,next=bi,two_first=two_first,
                       calls=sum(int(r["called"]) for r in base),first_ms=stats[0]["ms"],
                       second_ms=stats[1]["ms"],b1_ms=sum(k["ms"] for k in stats),b2_ms=st["ms"],
                       b1_cpu=sum(k["cpu_ms"] for k in stats),b2_cpu=st["cpu_ms"],base_mib=resident,
                       b1_mib=max(k["peak_mib"] for k in stats)-resident,b2_mib=st["peak_mib"]-resident)
                event = dict(**row,ids=pair,b1=a,b2=b,b1_stats=stats,b2_stats=st,check=diffs)
                print(json.dumps(event,allow_nan=False),file=log)
                samples.append(row)
                if phase!="warm":
                    rows_out.append(row)
            log.flush()
            print(p,case,phase,len(samples),*(round(stat([r[k] for r in samples])["mean_ms"],3)
                  for k in ("b1_ms","b2_ms")),flush=True)


@torch.inference_mode()
def main(unit=Double):
    t12,a12,q12 = parents()[:3]
    meta = read(t12)
    assert read(a12)["source"]==t12 and read(q12)["index"]["far"]==NAME
    old = {r["id"]:r for r in read_jsonl(parent_file(t12,"latency.jsonl"))
           if r["phase"]=="forward" and r["arm"]==NAME}
    assert len(old)==506
    rows = []
    sides = (280,784)
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,model = timed(lambda:Small(meta["asset"]))
        _,warm = timed(lambda:prepare(sides))
        programs,one = timed(lambda:{(s,(12,)):Several(tower,s,(12,)) for s in sides})
        two,both = timed(lambda:{s:unit(tower,s) for s in sides})
        for p in P:
            serve(p,old,programs,two,read(t12,p+".json"),log,rows)
    assert len(rows)==2*(506+200*6)
    table("pairs.csv",rows)
    events = read_jsonl(OUT/"latency.jsonl")
    checks = {}
    for j,name in enumerate(("b1","b2")):
        errors = [r for e in events for r in e["check"][j]]
        checks[name] = {k:(max if k in ("raw","z") else sum)(d[k] for d in errors) for k in errors[0]}
    save("summary.json",dict(source=t12,audit=a12,queue=q12,asset=meta["asset"],arm=NAME,
           products=P,seed=SEED,program=unit.__name__,count=len(rows),checks=checks,warm=10,model=model,
           prep=warm,b1=one,b2=both,items_per_mode=len(events)*2,
           scope="Two PIL RGB inputs to decisions, both available. No arrival clock or queue time."))


if __name__=="__main__":
    main()

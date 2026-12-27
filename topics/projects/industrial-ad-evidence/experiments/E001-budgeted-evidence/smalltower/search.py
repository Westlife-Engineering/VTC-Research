"""DINO5a. Upper bounds followed by dense verification of selected patches.

No tuning uses the current or any future query. Coarse candidate sets are
fixed, disjoint tiles of the merged raster, same orientation in all 8 refs.
Count ties by keeping all remaining candidates at a common upper bound.
Final score and top cell indices need not be read back until the decision.
"""
import time,json,sys
import torch
import torch.nn.functional as F
import numpy as np
from common import OUT,save,expired
from contrast.score import P
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import read,parents,table
from smalltower.encoder import Small
from smalltower.resize import Tiles
from smalltower.score import load as maps
from smalltower.bounds import MARGIN
from accelerated.bench import stamp,timed
from timing import observe,stat

SCHEDULE={"all":(0,()),"t1":(1,(128,512)),"t2":(2,(64,256)),
          "t4":(4,(64,256)),"t2small":(2,(32,128,512)),"t4small":(4,(32,128,512))}


def summarize(vals):
    return vals.topk(2).values.double().mean()


def order(n,t,device):
    return (torch.arange(n*n,device=device)
        .reshape(n//t,t,n//t,t).transpose(1,2).reshape(-1))


class Bank:
    def __init__(self,ref,tiles=(1,2,4)):
        assert len(ref)==8 and ref.shape[-2:]==(4,384)
        self.n=round(ref.shape[1]**.5)
        assert self.n**2==ref.shape[1]
        ref=F.normalize(ref.float(),dim=-1)
        self.keys=ref.permute(1,0,2,3).reshape(-1,384).contiguous()
        self.tile={}
        for t in tiles:
            assert t>=1 and self.n%t==0
            ix=order(self.n,t,ref.device)
            groups=len(ix)//t**2
            key=(self.keys.view(-1,32,384).index_select(0,ix).view(groups,32*t**2,384)
                 if t!=1 else self.keys.view(groups,32,384))
            self.tile[t]=(ix,ix.argsort(),key.transpose(1,2))

    def bytes(self):
        return {k:sum(t.numel()*t.element_size() for t in v) for k,v in self.tile.items()}

    def bound(self,q,t):
        ix,inv,keys=self.tile[t]
        z=q.view(-1,4,384)
        if t!=1:
            z=z.index_select(0,ix).view(-1,4*t*t,384)
        distances=1-torch.bmm(z,keys).amax(-1)
        if t!=1:
            distances=distances.view(-1,4).index_select(0,inv)
        return distances.flatten()

    def whole(self,q):
        return 1-(q@self.keys.T).amax(-1)

    def refine(self,x,t,limits):
        q=F.normalize(x.float().view(-1,384),dim=-1)
        if t==0:
            z=self.whole(q).view(-1,4).amax(-1)
            return z,len(q),1,len(q)
        u=self.bound(q,t)
        cells=torch.full((self.n**2,),-1.,device=q.device,dtype=q.dtype)
        # Each round recomputes a top-k index list. Repeating topk at
        # tied values need not preserve prefix order across sizes, so the
        # whole prefix is recomputed. Count all repeats in the work.
        work=0
        for i,k in enumerate(limits):
            if k+1>=len(q):
                break
            v,ix=u.topk(k+1)
            ids=ix[:k]
            dist=self.whole(q.index_select(0,ids))
            cells.scatter_reduce_(0,ids//4,dist,reduce="amax",include_self=True)
            work+=k
            second=cells.topk(2).values[1]
            if bool(second>v[-1]+MARGIN):
                return cells,work,i+1,k
        return self.whole(q).view(-1,4).amax(-1),work+len(q),i+2,len(q)


def feature(tower,s,im):
    return tower.features(im,s,(12,))[12]


def pack(tower,side,refs):
    return Bank(torch.stack([feature(tower,side,im) for im in refs]))


def verify_one(bank,x,truth,results):
    direct=results["all"][0]
    exact=torch.from_numpy(np.array(truth,copy=True)).cuda()
    err=float((direct-exact.amax(-1)).abs().max())
    cap=0.
    q=F.normalize(x.float().view(-1,384),dim=-1)
    for t in bank.tile:
        up=bank.bound(q,t)
        cap=max(cap,float((exact.view(-1)-up).max()))
    assert err<2e-6 and cap<MARGIN
    ids=lambda v:torch.argsort(v,descending=True,stable=True)[:2]
    score_error=max(abs(float(summarize(res[0])-summarize(direct))) for res in results.values())
    position=sum(int(not torch.equal(ids(res[0]),ids(direct))) for res in results.values())
    assert score_error<2e-6
    return dict(dense_error=err,worst_bound_gap=cap,score_error=score_error,location=position)


def product(p,side,tower,curve,out):
    row,h,_,ref=groups(p)
    old=read(curve,p+".json")
    assert old["ids"]==[r["id"] for r in row+h]
    run=read(curve)["index"][p][str(side)]
    assert read(run,"design.json")["ids"]==old["ids"]
    truth=maps(run,"half",side)[:len(row),-1,2]
    normals=list(map(load_rgb,ref))
    bank,load=timed(lambda:pack(tower,side,normals))
    cut=max(old["scores"][f"{side}.half.b12.global.cell2"][:16])
    score={k:[] for k in SCHEDULE}
    tests=[];lat=[]
    for i,r in enumerate(row):
        expired()
        x=feature(tower,side,load_rgb(r))
        results={}
        names=list(SCHEDULE)
        if i%2:
            names.reverse()
        for k in names:
            t,limits=SCHEDULE[k]
            torch.cuda.reset_peak_memory_stats()
            start=stamp()
            result=bank.refine(x,t,limits)
            v=float(summarize(result[0]))
            ms=(stamp()-start)*1e-6
            results[k]=result
            score[k].append(v)
            if i>=16:
                event=dict(product=p,id=r["id"],side=side,arm=k,raw=v,ms=ms,work=result[1],
                           calls=result[2],resolved=result[3],allocated_mib=torch.cuda.max_memory_allocated()/2**20)
                lat.append(event)
                print(json.dumps(event,allow_nan=False),file=out)
        tests.append(dict(id=r["id"],product=p,**verify_one(bank,x,truth[i],results)))
        if i%50==0:
            print(p,side,i,len(row),max(q["score_error"] for q in tests),flush=True)
    table(p+".csv",tests)
    labels={k:np.array(v)>max(v[:16]) for k,v in score.items()}
    old=np.asarray(old["scores"][f"{side}.half.b12.global.cell2"][:len(row)])
    same={k:int(np.sum(b!=(old>cut))) for k,b in labels.items()}
    save(p+".json",dict(load=load,order=[r["id"] for r in row],scores=score,changes=same,
         tile_bytes=bank.bytes(),full_bytes=bank.keys.numel()*bank.keys.element_size(),cut=cut,
         error=max(x["score_error"] for x in tests),location=sum(x["location"] for x in tests)))
    return lat,same,tests


@torch.inference_mode()
def main():
    asset,curve,pixels,bounds=parents()[:4]
    side=int(sys.argv[1])
    products=sys.argv[2:] or list(P)
    assert side in (336,672,784,896) and side in read(pixels)["usable"] and read(bounds)["curves"]==curve
    assert set(products)<=set(P) and len(products)==len(set(products))
    pool=Tiles(4)
    times=[];err=[];flips=0
    try:
        with observe(),(OUT/"timing.jsonl").open("x") as out:
            tower=Small(asset)
            tower.resize=pool
            for p in products:
                v,c,d=product(p,side,tower,curve,out)
                times+=v
                flips+=sum(c.values())
                err+=d
    finally:
        pool.close()
    agg=[]
    for k,(t,limits) in SCHEDULE.items():
        group=[x for x in times if x["arm"]==k]
        n=(side//14)**2
        avg=np.mean([x["work"] for x in group])
        d=dict(side=side,arm=k,**stat([x["ms"] for x in group]),patches=n,work=avg,
            fraction=avg/n+(t*t/(n/4) if t else 0),rounds=np.mean([x["calls"] for x in group]),
            full=sum(x["resolved"]==n for x in group),first=sum(x["calls"]==1 for x in group),
            peak_mib=max(x["allocated_mib"] for x in group))
        agg.append(d)
        print(k,*(round(d[x],5) for x in "mean_ms p95_ms fraction rounds full first".split()))
    table("summary.csv",agg)
    save("summary.json",dict(asset=asset,curve=curve,bounds=bounds,pixels=pixels,side=side,
         products=products,n=len(err),schedule=SCHEDULE,flips=flips,margin=MARGIN,
         max_dense=max(x["dense_error"] for x in err),max_score=max(x["score_error"] for x in err),
         max_gap=max(x["worst_bound_gap"] for x in err),different_positions=sum(x["location"] for x in err),
         scope="Hot features to synchronized host score. Alternating direction; exploratory, not RGB latency.",
         fraction="Coarse and completed FP32 dot products including repeated prefixes vs dense global."))


if __name__=="__main__":
    main()

"""DINO40c1. Regress 2-bank search to independent D29b dense per-object distances."""
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,save,parent_file
from contrast.score import P
from ensemblebank.model import Two,S,N
from fastpixels import prepare,device_rgb
from peakspace.peaks import select
from reservoir.geometry import predict
from reservoir.live import feature
from reservoir.screen import panel
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.bounds import MARGIN
from smalltower.encoder import Small
from smalltower.peaks import raster
from subpatch.online import neighborhoods
from subpatch.service import Early
from timing import observe

DRAWS=(0,1,2)

def bench(p,prog,source,orders,fixed,fit):
    rows,h,g,meta,cube=panel(source,p)
    from reservoir.distances import extension
    from evidence.verify import groups
    refs=groups(p)[3]+extension(meta["pool"],p)
    assert meta["refs"]==[r["id"] for r in refs]
    with np.load(parent_file(orders,p+".npz")) as f:
        assert meta["ids"]==f["ids"].tolist()
        saved={k:f[k] for k in f.files if k.startswith(("base.","0.","1.","2.")) or k=="order"}
    with np.load(parent_file(fit,p+".models.npz")) as f:
        w,bias=f["VH.weight"],f["VH.bias"]
    with np.load(parent_file(fixed,p+".npz")) as f:
        baseline=f["hi.64x0.VH"]
    assert read(fixed,p+".json")["ids"]==meta["ids"]
    images=[device_rgb(load_rgb(r)) for r in refs]
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    dev=[load_rgb(r) for r in rows[16:]]
    result=[];outputs=dict(ids=[r["id"] for r in rows],refs=meta["refs"])
    cubes=cube[64:64+len(rows)]
    for k in DRAWS:
        re=saved["order"][k]
        outputs[f"{k}.order"]=re
        model=Two(prog,[images[j] for j in re],w,bias)
        setup=model.fit(train)
        a,b=[cubes[:,part].min(1) for part in np.split(re,2)]
        fields={"min":np.minimum(a,b),"map32":(a.astype(float)+b)*.5}
        oracle={}
        for key,d in fields.items():
            v=select(d,N,"far32")
            prefix="base." if key=="min" else f"{k}."
            for name,x in (("ix",v.positions),("raw",v.score)):
                np.testing.assert_array_equal(x,saved[prefix+name][:len(rows)])
                outputs[f"{k}.{key}.{name}"]=x
            np.testing.assert_array_equal(v.score[:16],setup[key])
            near=d[np.arange(len(rows))[:,None,None],neighborhoods(N)[v.positions]]
            oracle[key]=v,near
            outputs[f"{k}.{key}.near"]=near
        lows=[];work=[];coords={key:[] for key in fields};tokens={key:[] for key in fields}
        for i in range(len(rows)):
            expired()
            q=feature(prog,train[i] if i<16 else device_rgb(dev[i-16]))
            u=model.bound(q,4)
            delta=[float((raster(u[:,j],N).cpu().numpy()-v[i]).min()) for j,v in enumerate((a,b))]
            assert min(delta)>=-MARGIN
            lows.append(delta)
            tested,steps,r=model.solve(q,model.fields(u),("map32","min"))
            work.append(steps)
            for key,(score,_,ix) in tested.items():
                ref,neigh=oracle[key]
                assert float(score)==ref.score[i],(p,k,i,key,score,ref.score[i])
                np.testing.assert_array_equal(ix.cpu().numpy(),ref.positions[i])
                near=model.neighborhood(q,ix,key)
                np.testing.assert_array_equal(near.cpu().numpy(),neigh[i])
                coords[key].append(model.locate(key,ix,near))
                pos=model.lut[1].index_select(0,ix)
                tokens[key].append(F.normalize(prog.third.reshape(-1,384).index_select(0,pos).float(),dim=-1).half().cpu().numpy())
        for key in fields:
            v,near=oracle[key]
            z=(near.astype(float)-v.score[:16].mean())/v.score[:16].std()
            center,_=predict(np.stack(tokens[key]),z,v.positions,N,w,bias)
            np.testing.assert_array_equal(center,coords[key])
            if key=="min":
                np.testing.assert_array_equal(center,baseline[:len(rows)])
            outputs[f"{k}.{key}.center"]=center
            outputs[f"{k}.{key}.tokens"]=np.stack(tokens[key])
        outputs[f"{k}.min_bound"]=lows
        outputs[f"{k}.work"]=work
        result.append(dict(product=p,draw=k,n=len(rows),patches=len(rows)*N*N*2,
                         lower=np.min(lows),mean=np.mean(work),wide=sum(x>64 for x in work),full=sum(x>320 for x in work)))
        del model
        print(result[-1],flush=True)
    np.savez_compressed(OUT/(p+".npz"),**outputs)
    return result

@torch.inference_mode()
def main():
    asset,orders,fixed,fit=parents()[:4]
    assert read(read(fixed)["models"])["fit"]==fit and read(fixed)["asset"]==asset
    source=read(read(orders)["parent"])["sources"][-1]
    with observe():
        prepare((S,))
        tower=Small(asset)
        prog=Early(tower,S)
        total=[r for p in P for r in bench(p,prog,source,orders,fixed,fit)]
    table("check.csv",total)
    save("summary.json",dict(asset=asset,source=source,pool=read(source)["pool"] if "pool" in read(source) else read(source,P[0]+".json")["pool"],
             orders=orders,fixed=fixed,fit=fit,products=P,side=S,draws=DRAWS,margin=MARGIN,
             inputs=sum(d["n"] for d in total),patches=sum(d["patches"] for d in total),
             lower=float(min(d["lower"] for d in total)),wide=sum(d["wide"] for d in total),full=sum(d["full"] for d in total)))
if __name__=="__main__":main()

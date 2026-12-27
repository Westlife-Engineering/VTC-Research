"""DINO26c1. Audit subpixel rounding under FP32 GEMMs of different lengths."""
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from mapfusion.subpixel import SUB
from peakspace.peaks import select
from phasegrid.score import split
from roles.data import load_rgb
from scorecard import read,parents,table
from smalltower.check_peaks import Several,stores
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.score import load,TAPS
from smalltower.service import upload
from subpatch.online import SIZES,FIXED,DELTA,center,neighborhoods

K=(18,32,64,96,128,192,256,512)


def disp(v):
    w=np.maximum(v.astype(float)-np.median(v.astype(float),axis=1,keepdims=True),0.)
    return SUB*(w@DELTA)/np.maximum(w.sum(1,keepdims=True),1.e-12)


def task(p,curve,programs,reference):
    rows,_,groups_,refs=groups(p)
    images=[device_rgb(load_rgb(r)) for r in rows]
    train=[device_rgb(load_rgb(r)) for r in refs]
    with np.load(parent_file(reference,p+".npz")) as f:
        fixed={k:f[k] for k in f if k.endswith(".median.ix")}
    rec=[];detail=[]
    for side in SIZES:
        expired()
        bank=stores(programs[side],train)[12]
        j=curve["index"][p][str(side)]
        cfg=read(j,"design.json")
        assert cfg["ids"][:len(rows)]==[r["id"] for r in rows]
        raw=split(load(j,"half",side)[:,TAPS.index(12),cfg["support"].index("global")],side)[:len(rows)]
        n=side//14
        tab=neighborhoods(n)
        perm=raster(torch.arange(n*n,device="cuda"),n)
        rules={k:select(raw,n,"far32" if k.endswith("f") else "g2")
               for k in FIXED if int(k[:3])==side}
        for i,r in enumerate(rows):
            expired()
            h,=upload(programs[side],images[i])
            q=F.normalize(h.float().view(-1,384),dim=-1)
            full=raster(bank.whole(q),n).cpu().numpy()
            full_err=abs(raw[i]-full).max()
            for k,sel in rules.items():
                ix=sel.positions[i]
                ids=tab[ix]
                val=raw[i,ids]
                mu=sel.score[:16].mean()
                sd=sel.score[:16].std()
                std=lambda a:(a.astype(float)-mu)/sd
                want=center(ix,n,std(val))
                assert want==fixed[k+".median.ix"][i].tolist()
                selected=perm[torch.tensor(ids.flatten(),device="cuda")]
                probes={0:full[ids]}
                if bank.step:
                    for count in K:
                        ixp=F.pad(selected,(0,count-len(selected)),value=0)
                        probes[count]=bank.whole(q.index_select(0,ixp))[:18].view(2,9).cpu().numpy()
                base=disp(std(val))
                for count,z in probes.items():
                    new=center(ix,n,z)
                    norm=center(ix,n,std(z))
                    err=abs(val-z)
                    rec.append(dict(product=p,arm=k,role=r["role"],id=r["id"],k=count,
                        full_err=full_err,neighbor_err=err.max(),affected=(err>0).sum(),
                        raw_flip=int(want!=new),norm_flip=int(want!=norm),
                        rounding_gap=np.abs(np.abs(np.modf(base)[0])-.5).min(),
                        shift_err=np.abs(disp(std(z))-base).max()))
                    if want!=new or want!=norm:
                        print("difference",p,k,i,count,want,new,norm,flush=True)
                        detail.append(dict(product=p,arm=k,id=r["id"],index=i,k=count,want=want,
                            center=new,stdcenter=norm,source=val.tolist(),local=z.tolist(),
                            subpixel=base.tolist(),test=disp(std(z)).tolist()))
        print(p,side,len(rec),flush=True)
    return rec,detail


@torch.inference_mode()
def main():
    asset,reference,curves=parents()[:3]
    prepare(SIZES)
    model=Small(asset)
    programs={s:Several(model,s,(12,)) for s in SIZES}
    rows=[];detail=[]
    for p in (P[4],*P[:4],P[5]):
        rec,d=task(p,read(curves),programs,reference)
        rows+=rec
        detail+=d
    table("errors.csv",rows)
    grouped=[]
    for k,n in sorted(set((d["arm"],d["k"]) for d in rows)):
        s=[d for d in rows if (k,n)==(d["arm"],d["k"])]
        grouped.append(dict(arm=k,k=n,n=len(s),**{x:sum(d[x] for d in s)
            for x in ("raw_flip","norm_flip","affected")},**{x:max(d[x] for d in s)
            for x in ("full_err","neighbor_err","shift_err")}))
    table("macro.csv",grouped)
    save("differences.json",detail)
    save("summary.json",dict(asset=asset,reference=reference,curve=curves,rows=len(rows),
        flips=len(detail),grid=K,description="k=0 reproduces a full GEMM. Other k include padding. Same query and banks."))


if __name__=="__main__":
    main()

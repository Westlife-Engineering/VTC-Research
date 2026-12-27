"""D60d1. Rectangular phase lattice at equal sequence length, both support and query."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from common import OUT,expired,parent_file,save,sha
from crossdata.records import LOCK,V03,samples
from lighttemplate.axes import P,SHAPES
from lighttemplate.rect import identify,locate,METRICS
from reexpand.core import apply
from roles.data import load_rgb
from scorecard import parents,read
from shiftlight.extract import Branch,priority
from shiftlight.plan import PLAN,regular
from smalltower.encoder import Small
from smalltower.search import Bank

GRID=("square","native")
ARMS=("b12","live98","live392","locked98","locked392")

def tap(t,x,h,w):
    return t.network.layernorm(x)[:,1:].view(h//2,2,w//2,2,384).permute(0,2,1,3,4).reshape(784,4,384)

def prefix(t,im,h,w):
    q=im.resize((w*14,h*14),Image.Resampling.BICUBIC)
    px=t.normalize(torch.from_numpy(np.array(q,copy=True)).to(t.device))
    x=apply(t.network,t.network.embeddings(px),0,3)
    return x,tap(t,x,h,w)

def stage(t,early,h,w,k):
    s=Branch(t,PLAN["live"+str(k)],early)
    layout=s.layout
    cells=torch.arange(3136,device=t.device).view(h//2,2,w//2,2).transpose(1,2).reshape(784,4)
    r=torch.arange(784,device=t.device)
    phase=2*((r//(w//2))%2)+(r%(w//2))%2
    if h==w:
        assert torch.equal(cells,layout.cells) and torch.equal(phase,layout.phase)
    layout.cells=cells
    layout.phase=phase
    assert torch.equal(phase.bincount(),torch.full((4,),196,device=t.device))
    return s

def prepare(t,images,h,w,old):
    z=[prefix(t,im,h,w) for im in images]
    early=F.normalize(torch.stack([v for _,v in z]).float(),dim=-1)
    early=early.permute(1,0,2,3).reshape(784,32,384).contiguous()
    stages={k:stage(t,early,h,w,k) for k in (98,392)}
    refs={a:[] for a in ARMS[:3]}
    for j,(x,v) in enumerate(z):
        q=F.normalize(v.float(),dim=-1)
        keep=priority(q,early,j)
        reduced=torch.cat([early[:,:4*j],early[:,4*(j+1):]],dim=1)
        torch.testing.assert_close(keep,1-torch.bmm(q,reduced.transpose(1,2)).amax(2).amin(1),rtol=0,atol=2.e-6)
        refs["b12"].append(tap(t,apply(t.network,x,3,12),h,w))
        for k,s in stages.items():
            y,selected=s.selected(x,keep)
            if h==w:
                np.testing.assert_array_equal(selected.cpu().numpy(),old[f"live{k}.refs"][j])
            refs[f"live{k}"].append(tap(t,y,h,w))
    banks={a:Bank(torch.stack(v),tiles=()) for a,v in refs.items()}
    return early,stages,banks

def infer(t,im,h,w,state,previous):
    early,stages,banks=state
    x,v=prefix(t,im,h,w)
    keep=priority(F.normalize(v.float(),dim=-1),early)
    index=torch.arange(3136,device=t.device)
    def raster(x):
        return x.reshape(h//2,w//2,2,2).transpose(1,2).reshape(-1)
    raw={}
    for a in ARMS:
        donor=a.replace("locked","live")
        if previous is None and donor!=a:
            for key in tuple(raw):
                if key.startswith(donor+"."):
                    raw[key.replace(donor,a)]=raw[key]
            continue
        if a=="b12":
            z=apply(t.network,x,3,12)
        else:
            k=PLAN[a].k
            p=keep if a==donor else previous
            z,selected=stages[k].selected(x,p)
            raw[a+".fine"]=selected.cpu().numpy()
        b=tap(t,z,h,w)
        dist=banks[donor].whole(F.normalize(b.float().view(-1,384),dim=1))
        field=raster(dist).cpu().numpy()
        raw[a+".field"]=field
        for metric in METRICS:
            ix=identify(field,h,w,metric)
            pos=raster(index)[torch.tensor(ix,device=t.device)]
            feat=F.normalize(v.view(-1,384).index_select(0,pos).float(),dim=1).half()
            raw[a+"."+metric+".ix"]=ix
            raw[a+"."+metric+".third"]=feat.cpu().numpy()
    return raw,keep

@torch.inference_mode()
def main():
    v03,job,geo,c2,c3,asset,old,fit=parents()[:8]
    assert v03==V03 and read(c3)["source"]==c2 and read(c2)["source"]==job and read(c2)["geo"]==geo
    assert read(job)["source"]==old and read(c2)["asset"]==asset and read(c2)["fit"]==fit
    assert read(job)["manifest"]==read(c2)["manifest"]==read(old)["manifest"]==LOCK
    heads=[]
    for p,digest in sorted(read(old)["weights"].items()):
        with np.load(parent_file(fit,p+".models.npz")) as f:
            a,b=f["VH.weight"],f["VH.bias"]
            assert sha(a.tobytes()+b.tobytes())==digest
            heads.append((a,b))
    assert len(heads)==6
    refs,rows=samples(P)
    assert [r["id"] for r in refs]==read(c2)["refs"] and [r["id"] for r in rows]==read(c2)["ids"]
    prior=regular(rows)
    with np.load(parent_file(job,P+".npz")) as f:
        base={k:f[k] for k in f.files if k.split(".")[0] in ARMS}
    with np.load(parent_file(c2,P+".npz")) as f:
        check={a:f[a+".b3"] for a in GRID}
    t=Small(asset)
    images=[load_rgb(r) for r in refs]
    states={a:prepare(t,images,*SHAPES[a],base) for a in GRID}
    n=len(rows)
    records={a:[None]*n for a in GRID}
    belief={a:[None]*n for a in GRID}
    for j,i in enumerate(sorted(range(n),key=lambda i:prior[i]!=i)):
        expired()
        im=load_rgb(rows[i])
        for a in GRID:
            prev=belief[a][prior[i]]
            assert (prior[i]==i)==(prev is None)
            records[a][i],belief[a][i]=infer(t,im,*SHAPES[a],states[a],prev)
        if j%32==0:
            print(j,flush=True)
    for a in GRID:
        h,w=SHAPES[a]
        rec={k:np.stack([d[k] for d in records[a]]) for k in records[a][0]}
        rec["b3"]=torch.stack(belief[a]).cpu().numpy()
        np.testing.assert_array_equal(check[a],rec["b3"])
        for arm in ARMS:
            field=rec[arm+".field"]
            if arm!="b12":
                k=PLAN[arm].k
                v=rec["b3"][prior] if arm.startswith("locked") else rec["b3"]
                cells=np.argsort(-v,axis=1,kind="stable")[:,:k]
                patch=np.arange(3136).reshape(h//2,2,w//2,2).transpose(0,2,1,3).reshape(784,4)
                np.testing.assert_array_equal(np.sort(patch[cells].reshape(n,-1),axis=1),rec.pop(arm+".fine"))
                rec[arm+".cells"]=cells.astype(np.uint16)
                if h==w:
                    np.testing.assert_array_equal(cells,base[arm+".cells"])
            for metric in METRICS:
                tag=arm+"."+metric+"."
                ix=rec[tag+"ix"]
                s=field[np.arange(n)[:,None],ix].astype(float).mean(1)
                point,center=locate(field,ix,s,rec[tag+"third"],h,w,heads)
                rec[tag+"score"]=s
                rec[tag+"point"]=point
                rec[tag+"center"]=center
            if h==w:
                np.testing.assert_array_equal(field,base[arm+".field"])
                for key in ("ix","score","third","point"):
                    np.testing.assert_array_equal(rec[arm+".square."+key],base[arm+"."+key])
        np.savez_compressed(OUT/(a+".npz"),**rec)
    save("summary.json",dict(manifest=LOCK,source=job,geo=geo,c2=c2,c3=c3,fit=fit,asset=asset,n=n,
        refs=read(c2)["refs"],ids=read(c2)["ids"],grids=GRID,arms=ARMS,metrics=METRICS,
        peak_mib=torch.cuda.max_memory_allocated()/2**20))

if __name__=="__main__":
    main()

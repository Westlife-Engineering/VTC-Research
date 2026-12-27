"""DINO60c2. Fixed-area grids, full bank at B11. No access to labels in selection."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from common import OUT,expired,parent_file,save,sha
from crossdata.records import LOCK,V03,samples
from lighttemplate.axes import P,H,W,SHAPES
from mapfusion.subpixel import SUB,move
from reexpand.core import apply
from roles.data import load_rgb
from scorecard import parents,read
from shiftlight.extract import priority
from smalltower.encoder import Small
from smalltower.search import Bank
from subpatch.features import quantize
from subpatch.online import DELTA
from subpatch.service import local_features

METRICS=("square","sensor")

def extract(t,im,h,w,check):
    assert h*w==3136 and im.size==(W,H)
    a=im.resize((w*14,h*14),Image.Resampling.BICUBIC)
    x=t.normalize(torch.from_numpy(np.array(a,copy=True)).to(t.device))
    assert x.shape==(1,3,h*14,w*14)
    net=t.network
    z=apply(net,net.embeddings(x),0,3)
    y=apply(net,z,3,11)
    if check:
        raw=net(pixel_values=x,output_hidden_states=True).hidden_states
        assert torch.equal(raw[3],z) and torch.equal(raw[11],y)
        assert torch.equal(t.normal(a),x)
    def tap(state):
        return net.layernorm(state)[:,1:].view(h//2,2,w//2,2,384).permute(0,2,1,3,4).reshape(784,4,384)
    return tap(z),tap(y)

def identify(x,h,w,key):
    i=x.argmax()
    y,u=np.divmod(np.arange(len(x)),w)
    a=(y-i//w)*w
    b=(u-i%w)*h
    # sensor dx units 4 times dy, sensor area = 4 H^2.
    r=4 if key=="sensor" else 1
    eligible=(a*a+r*r*b*b)*1024**2 > r*(32*h*w)**2
    j=np.where(eligible,x,-np.inf).argmax()
    assert i!=j and eligible[j]
    return np.array([i,j])

def locate(field,ix,score,third,h,w,heads):
    z=(field.astype(float)-score[:16].mean())/score[:16].std()
    y,x=np.divmod(ix[:,:,None],w)
    idx=(y+DELTA[:,0]).clip(0,h-1)*w+(x+DELTA[:,1]).clip(0,w-1)
    v=z[np.arange(len(z))[:,None,None],idx]
    joined=local_features("VH",v.reshape(-1,9),None,third.reshape(-1,384).astype(float))
    delta=quantize(np.stack([joined@a+b for a,b in heads]).mean(0).reshape(len(z),2,2))
    # Row stride in move() is the patch width, including for rectangles.
    return move(ix,w,delta),move(ix,w,np.zeros_like(delta))

def infer(t,images,keys,banks,check=False):
    row={}
    for name,(h,w) in SHAPES.items():
        a,b=extract(t,images,h,w,check)
        q=F.normalize(a.float(),dim=-1)
        score=priority(q,keys[name])
        raw=banks[name].whole(F.normalize(b.float().view(-1,384),dim=1))
        def raster(x):
            return x.reshape(h//2,w//2,2,2).transpose(1,2).reshape(-1)
        field=raster(raw).cpu().numpy()
        row[name+".field"]=field
        row[name+".b3"]=score.cpu().numpy()
        for key in METRICS:
            ix=identify(field,h,w,key)
            pos=raster(torch.arange(h*w,device=t.device))[torch.tensor(ix,device=t.device)]
            val=F.normalize(a.view(-1,384).index_select(0,pos).float(),dim=1).half()
            tag=name+"."+key+"."
            row[tag+"ix"]=ix
            row[tag+"third"]=val.cpu().numpy()
    return row

@torch.inference_mode()
def main():
    v03,job,geo,c1,asset,old,fit=parents()[:7]
    assert v03==V03 and read(c1)["source"]==job and read(c1)["geo"]==geo
    assert read(job)["asset"]==asset and read(job)["fit"]==fit and read(job)["source"]==old
    assert read(job)["manifest"]==read(c1)["manifest"]==read(old)["manifest"]==LOCK
    heads=[]
    for p,digest in sorted(read(old)["weights"].items()):
        with np.load(parent_file(fit,p+".models.npz")) as f:
            a,b=f["VH.weight"],f["VH.bias"]
            assert sha(a.tobytes()+b.tobytes())==digest
            heads.append((a,b))
    assert len(heads)==6
    refs,rows=samples(P)
    info=read(job,P+".json")
    assert info["refs"]==[r["id"] for r in refs] and info["ids"]==[r["id"] for r in rows]
    t=Small(asset)
    images=[load_rgb(r) for r in refs]
    keys={};banks={}
    for name,(h,w) in SHAPES.items():
        early,late=zip(*(extract(t,im,h,w,i==0) for i,im in enumerate(images)),strict=True)
        keys[name]=F.normalize(torch.stack(early).float(),dim=-1).permute(1,0,2,3).reshape(784,32,384).contiguous()
        banks[name]=Bank(torch.stack(late),tiles=())
    data=[]
    for i,r in enumerate(rows):
        expired()
        data.append(infer(t,load_rgb(r),keys,banks,i in (0,16)))
        if i%40==0:
            print(i,flush=True)
    rec={k:np.stack([v[k] for v in data]) for k in data[0]}
    for name,(h,w) in SHAPES.items():
        field=rec[name+".field"]
        for key in METRICS:
            tag=name+"."+key+"."
            ix=rec[tag+"ix"]
            s=field[np.arange(len(data))[:,None],ix].astype(float).mean(1)
            point,center=locate(field,ix,s,rec[tag+"third"],h,w,heads)
            rec[tag+"score"]=s
            rec[tag+"point"]=point
            rec[tag+"center"]=center
    with np.load(parent_file(job,P+".npz")) as f:
        np.testing.assert_array_equal(rec["square.field"],f["b11.field"])
        np.testing.assert_array_equal(rec["square.b3"],f["b3"])
        order=np.argsort(-rec["square.b3"],axis=1,kind="stable")
        for k in (98,392):
            np.testing.assert_array_equal(order[:,:k],f[f"live{k}.cells"])
        for key in ("score","ix","third","point"):
            np.testing.assert_array_equal(rec["square.square."+key],f["b11."+key])
    np.savez_compressed(OUT/(P+".npz"),**rec)
    save("summary.json",dict(source=job,asset=asset,fit=fit,manifest=LOCK,c1=c1,geo=geo,shapes=SHAPES,
          n=len(rows),metrics=METRICS,peak_mib=torch.cuda.max_memory_allocated()/2**20,
          ids=info["ids"],refs=info["refs"],regression="B3, cells, B11 fields, pair, score, third, VH"))

if __name__=="__main__":
    main()

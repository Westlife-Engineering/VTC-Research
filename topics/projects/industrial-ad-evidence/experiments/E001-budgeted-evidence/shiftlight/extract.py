"""D45a. PIL V05 pixels, unmodified D37 stage arithmetic, matched reference paths."""
from dataclasses import asdict
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save,sha
from crossdata.records import CATS,LOCK,V03,samples
from peakspace.peaks import select
from phasegrid.score import split
from reexpand.core import apply,Layout
from reexpand.stage import Stage
from roles.data import load_rgb
from scorecard import parents,read,table
from shiftlight.plan import PLAN,regular
from smalltower.encoder import Small
from smalltower.peaks import PeakBank,raster
from transfergeometry.locations import locate


class Branch(Stage):
    """Run eager, keep the prefix once. Compare against Stage.compress unchanged."""
    def __init__(self,tower,route,early):
        self.route=route
        self.tower=tower
        self.early=early
        self.layout=Layout(route.design,tower.device)
        self.exclude=torch.zeros(8,device=tower.device,dtype=torch.bool)
        self.bias=None

    def selected(self,x,priority):
        fine,rest,phase=self.layout.indices(priority)
        z,frozen=self.layout.fold(x,fine,rest,phase)
        state=apply(self.tower.network,z,3,12)
        return self.layout.unfold(state,frozen,fine,rest),fine


def priority(q,early,omit=None):
    v=torch.bmm(q,early.transpose(1,2)).view(784,4,8,4)
    if omit is not None:
        v[:,:,omit]=-torch.inf
    return (1-v.amax((2,3))).amax(1)


def prefix(t,im):
    a=t.resize(im,784)
    x=t.network.embeddings(t.normalize(torch.from_numpy(np.array(a,copy=True)).to(t.device)))
    x=apply(t.network,x,0,3)
    h=t.tap(x,784)
    light=np.asarray(a.convert("L")).reshape(28,28,28,28).mean((1,3)).ravel()
    return x,h,light


def process(t,im,source,early,stages,oid=None,prior=None,check=False):
    x,h,light=source
    net=t.network
    q=F.normalize(h.float(),dim=-1)
    score=priority(q,early,oid)
    if check:
        raw=t.network(pixel_values=t.pixels(im,784),output_hidden_states=True).hidden_states
        assert torch.equal(raw[3],x)
        assert torch.allclose(score,1-torch.bmm(q,(early if oid is None else
            torch.cat([early[:,:4*oid],early[:,4*(oid+1):]],dim=1)).transpose(1,2)).amax(2).amin(1),rtol=0,atol=2.e-6)
    layers={784:h}
    outputs={}
    for s in (588,672):
        z=t.features(im,s,(3,12))
        layers[s]=z[3]
        outputs[str(s)]=z[12]
    y=apply(net,x,3,11)
    outputs["b11"]=t.tap(y,784)
    outputs["b12"]=t.tap(apply(net,y,11,12),784)
    if check:
        for j in (11,12):
            assert torch.equal(outputs[f"b{j}"],t.tap(raw[j],784))
    keep={}
    for name,stage in stages.items():
        if name.startswith("locked") and prior is None:
            old=name.replace("locked","live")
            outputs[name]=outputs[old]
            keep[name]=keep[old]
            continue
        z=prior if name.startswith("locked") else -score if name.startswith("reverse") else score
        final,fine=stage.selected(x,z)
        outputs[name]=t.tap(final,784)
        keep[name]=fine
        if check and name.startswith(("live","mean")):
            if oid is not None:
                stage.exclude[oid]=True
            a,b=stage.compress(x,h)
            if oid is not None:
                stage.exclude[oid]=False
            assert torch.equal(final,a) and torch.equal(b,fine)
    return outputs,keep,score,layers,light


def predict(b,x,h,n):
    q=F.normalize(x.float().view(-1,384),dim=-1)
    dist=b.whole(q)
    score,_,ix=b.choose(dist,"far32")
    pos=raster(b.index,n)[ix]
    feat=F.normalize(h.view(-1,384).index_select(0,pos).float(),dim=1).half()
    return raster(dist,n).cpu().numpy(),float(score),ix.cpu().numpy(),feat.cpu().numpy()


def product(p,t,heads,old):
    refs,rows=samples(p)
    ids=[r["id"] for r in rows]
    refids=[r["id"] for r in refs]
    assert len(set(ids+refids))==len(ids)+8
    src=read(read(old)["prior"])["index"][p]
    cfg=read(src)
    assert cfg["asset"]==t.asset and cfg["manifest_sha256"]==LOCK
    assert cfg["ids"]==ids and cfg["refs"]==refids
    oldmap=split(np.load(parent_file(src,"672.npy"))[:,cfg["support"].index("global")],672)
    imgs=[load_rgb(r) for r in refs]
    batches=[prefix(t,im) for im in imgs]
    early=F.normalize(torch.stack([q[1] for q in batches]).float(),dim=-1)
    early=early.permute(1,0,2,3).reshape(784,32,384).contiguous()
    stages={k:Branch(t,r,early) for k,r in PLAN.items() if r.begin}
    banks={k:[] for k in PLAN}
    stored={k+".refs":[] for k in stages}
    for i,im in enumerate(imgs):
        expired()
        feats,keep,score,_,_=process(t,im,batches[i],early,stages,i,check=i==0)
        for k in PLAN:
            banks[k].append(feats[k])
        for k in stages:
            stored[k+".refs"].append(keep[k].cpu().numpy().astype(np.uint16))
    banks={k:PeakBank(torch.stack(v),PLAN[k].side,tile=0) for k,v in banks.items()}
    m=regular(rows)
    order=sorted(range(len(ids)),key=lambda i:m[i]!=i)
    views={k:[None]*len(ids) for k in PLAN}
    kept={k:[None]*len(ids) for k in stages}
    belief=[None]*len(ids)
    lights=[None]*len(ids)
    for rank,i in enumerate(order):
        expired()
        im=load_rgb(rows[i])
        lock=None if m[i]==i else belief[m[i]]
        assert (lock is None)==(m[i]==i)
        feats,keep,belief[i],layers,lights[i]=process(t,im,prefix(t,im),early,stages,
                                                    prior=lock,check=i in (0,16))
        for k,r in PLAN.items():
            views[k][i]=predict(banks[k],feats[k],layers[r.side],r.side//14)
            if k in stages:
                kept[k][i]=keep[k].cpu().numpy().astype(np.uint16)
        np.testing.assert_array_equal(views["672"][i][0],oldmap[i])
        if rank%40==0:
            print(p,rank,len(ids),flush=True)
    raw={k:np.stack(v) for k,v in stored.items()}
    raw.update(b3=torch.stack(belief).cpu().numpy(),light=np.stack(lights),reg=m)
    for k,r in PLAN.items():
        field,score,ix,third=map(np.stack,zip(*views[k],strict=True))
        n=r.side//14
        baseline=select(field,n,"far32")
        np.testing.assert_array_equal(score,baseline.score)
        np.testing.assert_array_equal(ix,baseline.positions)
        z=(field.astype(float)-score[:16].mean())/score[:16].std()
        loc,_=locate(z,third,ix,n,heads)
        if k=="672":
            with np.load(parent_file(old,p+".336.npz")) as f:
                np.testing.assert_array_equal(f["high"],loc)
                np.testing.assert_array_equal(f["fixed"],score>score[:16].max())
        for key,a in dict(score=score,ix=ix,point=loc[2],field=field,third=third).items():
            raw[k+"."+key]=a
        if k in stages:
            keep=np.stack(kept[k])
            ss=raw["b3"]
            priority=ss[m] if k.startswith("locked") else -ss if k.startswith("reverse") else ss
            want=np.argsort(-priority,axis=1,kind="stable")[:,:r.k]
            g=np.arange(3136).reshape(28,2,28,2).transpose(0,2,1,3).reshape(784,4)
            np.testing.assert_array_equal(keep,np.sort(g[want].reshape(len(ids),-1),axis=1))
            raw[k+".cells"]=want.astype(np.uint16)
    np.savez_compressed(OUT/(p+".npz"),**raw)
    save(p+".json",dict(source=src,ids=ids,refs=refids))
    return dict(product=p,queries=len(rows),frames=len(rows)-16,scenes=sum(i==k for i,k in enumerate(m))-16,
                maps=oldmap.size,head_sites=2*len(rows),arms=len(PLAN))


@torch.inference_mode()
def main():
    v03,asset,old,fit=parents()[:4]
    assert v03==V03 and read(old)["fit"]==fit and read(old)["manifest"]==LOCK
    heads=[]
    for p,digest in sorted(read(old)["weights"].items()):
        with np.load(parent_file(fit,p+".models.npz")) as f:
            w,b=f["VH.weight"],f["VH.bias"]
            assert sha(w.tobytes()+b.tobytes())==digest
            heads.append((w,b))
    assert len(heads)==6
    t=Small(asset)
    t.asset=asset
    result=[product(p,t,heads,old) for p in CATS]
    assert sum(z["scenes"] for z in result)==87 and sum(z["frames"] for z in result)==542
    table("verified.csv",result)
    save("summary.json",dict(manifest=LOCK,source=old,asset=asset,fit=fit,
          plans={k:asdict(v) for k,v in PLAN.items()},peak_mib=torch.cuda.max_memory_allocated()/2**20,
          checked=sum(z["maps"] for z in result),sites=sum(z["head_sites"] for z in result)))


if __name__=="__main__":
    main()

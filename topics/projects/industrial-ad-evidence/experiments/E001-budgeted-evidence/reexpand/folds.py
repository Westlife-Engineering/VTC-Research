"""DINO43a. Rebuild both prefix allocation and final lookup on disjoint support groups."""
import sys
from dataclasses import asdict
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from reexpand.dense import centers,head
from reexpand.propose import NAMES
from reexpand.stage import Route,programs,build
from reservoir.distances import extension
from roles.data import load_rgb
from scorecard import read,parents,table
from smalltower.encoder import Small
from smalltower.service import upload
from subpatch.online import grid


def design():
    controls=(Route(588,12),Route(784,11),Route(784,12))
    both=tuple(Route(784,stop,3,11,k,rep) for stop in (11,12)
               for k in (98,196,392) for rep in ("phase","mean"))
    others=tuple(Route(784,12,3,11,k,rep) for k in (98,196,392) for rep in ("hard","easy"))
    last=tuple(Route(784,12,3,12,k,rep) for k in (98,196,392) for rep in ("phase","mean"))
    return controls+both+others+last


def data(pool,p,fold):
    rows,h,_,old=groups(p)
    members=old+extension(pool,p)
    k=8*fold
    refs=members[k:k+8]
    rest=members[:k]+members[k+8:]
    assert len(refs)==8 and len(rest)==56
    items=rows+h+rest
    for key in ("group","id","file_sha256"):
        assert len({x[key] for x in refs+items})==len(items)+len(refs)
    return rows,h,rest,refs


def observe(z,third,bank,tab):
    u=F.normalize(z.float().view(-1,384),dim=-1)
    raw=bank.whole(u)
    score,_,pair=bank.choose(raw,"far32")
    centers=tab[1].index_select(0,pair)
    t=F.normalize(third.view(-1,384).index_select(0,centers).float(),dim=1).half()
    near=raw[tab[1][tab[0][pair]]]
    return float(score),pair.cpu().numpy(),near.cpu().numpy(),t.cpu().numpy()


def early(third,ref):
    q=F.normalize(third.float(),dim=-1)
    return (1-torch.bmm(q,ref.transpose(1,2)).amax(2)).amax(1)


def extract(stages,taps,fold,p,probe,pool,score,prior):
    rows,h,rest,refs=data(pool,p,fold)
    prefix=rows+h
    if probe:
        prefix=prefix[:20]
        rest=rest[:3]
    items=prefix+rest
    n=len(prefix)
    model=head(read(score)["fit"],p)
    banks=build(stages,taps,[device_rgb(load_rgb(r)) for r in refs])
    tab={s:grid(s) for s in {r.side for r in stages}}
    values={r:[] for r in stages}
    seen=[]
    base=stages[Route(784,12,3,11,98,"phase")]
    for row in items:
        expired()
        rgb=device_rgb(load_rgb(row))
        rank=None
        for r,stage in stages.items():
            z,third,ix=upload(stage,rgb)
            if r.begin:
                if rank is None:
                    raw=early(third,base.early)
                    rank=raw.argsort(descending=True,stable=True)
                    seen.append(raw.cpu().numpy())
                fine=base.layout.cells.index_select(0,rank[:r.k]).flatten().sort().values
                assert torch.equal(fine,ix)
            values[r].append(observe(z,third,banks[r][0],tab[r.side]))
    out={"aligned":np.stack(seen)}
    checks=0
    ids=[x["id"] for x in prefix]
    assert ids==read(score,p+".json")["ids"][:n]
    refids=[x["id"] for x in refs]
    if fold==0:
        assert refids==read(score,p+".json")["refs"]
        assert read(prior,p+".json")["ids"][:8+n]==refids+ids
        old=np.load(parent_file(prior,p+".npy"),allow_pickle=False)
        np.testing.assert_array_equal(out["aligned"][:n],old[8:8+n,NAMES.index("aligned")])
        checks+=n
    with np.load(parent_file(score,p+".npz")) as f:
        for r in stages:
            s,ix,near,t=map(np.stack,zip(*values[r],strict=True))
            assert np.isfinite(s).all() and np.std(s[:16])>1.e-8
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            z=(near.astype(float)-np.mean(s[:16]))/np.std(s[:16])
            point=centers(z,ix,t,r.side//14,model)
            for key,val in dict(s=s,ix=ix,point=point).items():
                if fold==0:
                    np.testing.assert_array_equal(val[:n],f[r.name+"."+key][:n])
                    checks+=n
                out[r.name+"."+key]=val
            out[r.name+".support"]=banks[r][1].cpu().numpy().astype(np.uint16)
            out[r.name+".near"]=near
            out[r.name+".third"]=t
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(ids=ids,refs=refids,rest=[x["id"] for x in rest]))
    print(p,fold,len(items),len(stages),checks,flush=True)
    return dict(product=p,fold=fold,aligned=len(seen),routes=len(stages),
                checked=checks,retained=len(items)*sum(bool(r.begin) for r in stages))


@torch.inference_mode()
def main():
    pool,score,prior=parents()[:3]
    fold=int(sys.argv[1])
    assert fold in range(8) and read(prior)["depth"]==3
    probe="probe" in sys.argv
    asset=read(prior)["asset"]
    choices=design()
    prepare(sorted({r.side for r in choices}))
    stages,taps=programs(Small(asset),choices)
    stats=[extract(stages,taps,fold,p,probe,pool,score,prior) for p in (P[:1] if probe else P)]
    table("by.csv",stats)
    save("summary.json",dict(pool=pool,score=score,prior=prior,asset=asset,fold=fold,fit=read(score)["fit"],
          probe=probe,routes={r.name:asdict(r) for r in choices},checked=sum(v["checked"] for v in stats),
          retained=sum(v["retained"] for v in stats),peak_mib=torch.cuda.max_memory_allocated()/2**20,
          order="T16, development, same-type visibility control, then all 56 normals outside support."))


if __name__=="__main__":
    main()

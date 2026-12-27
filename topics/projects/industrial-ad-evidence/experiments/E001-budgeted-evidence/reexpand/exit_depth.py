"""DINO64a. Early exits with and without a frozen coarse stream."""
import sys
from dataclasses import asdict
from contextlib import ExitStack
import numpy as np
import torch
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import device_rgb,prepare
from nativerange.dense import encode
from reexpand.dense import centers,head
from reexpand.folds import data,observe
from reexpand.stage import Route,programs,build
from reexpand.timing_split import expected
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload
from subpatch.online import grid,local
from torch.nn import functional as F

DEPTHS=(8,9,10,11)
BUDGETS=((98,"mean"),(196,"mean"),(294,"mean"),(392,"mean"),(98,"phase"),(392,"phase"))


def compressed(depth=10):
    return tuple(Route(784,depth,3,depth,k,rep) for k,rep in BUDGETS)


def supplement():
    return tuple(Route(784,d,3,d,k,"mean") for d,k in ((9,196),(9,294),(9,392),(11,294)))


def collect(records,n,model):
    s,ix,near,t=map(np.stack,zip(*records,strict=True))
    np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
    assert s[:16].std()>1.e-8
    point=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,n,model)
    return dict(s=s,ix=ix,point=point,near=near,third=t)


def native(p,info,jobs,prior,net,program,probe):
    side=program.side
    tab=grid(side)
    rows,h,rest,refs=data(info["pool"],p,0)
    seq=rows+h
    group=refs+rest
    n=len(seq)
    model=head(info["fit"],p)
    ids=[r["id"] for r in seq]
    ref=[r["id"] for r in group]
    assert read(prior,p+".json")==dict(ids=ids,refs=ref[:8],members=ref)
    cache=encode(net,program,seq+group)
    out={}
    checks=[]
    with ExitStack() as stack:
        check=stack.enter_context(np.load(parent_file(prior,p+".npz")))
        for fold,job in enumerate(jobs[:1] if probe else jobs):
            expired()
            k=8*fold
            assert read(job,p+".json")==dict(ids=ids,refs=ref[k:k+8],rest=ref[:k]+ref[k+8:])
            support=list(range(n+k,n+k+8))
            query=list(range(n+k))+list(range(n+k+8,n+64))
            old=stack.enter_context(np.load(parent_file(job,p+".npz")))
            for j,d in enumerate(DEPTHS,1):
                name=Route(side,d).name
                prefix=f"f{fold}.{name}."
                records=[]
                bank=PeakBank(torch.stack([cache[i][j] for i in support]),side)
                for i in query:
                    z=cache[i][j]
                    rec=observe(z,cache[i][0],bank,tab)
                    if fold==0:
                        score,ix,_,_=bank.complete(z,"far32")
                        near=local(bank,F.normalize(z.float().view(-1,384),dim=1),ix,tab)[0]
                        assert float(score)==rec[0]
                        np.testing.assert_array_equal(ix.cpu().numpy(),rec[1])
                        np.testing.assert_array_equal(near.cpu().numpy(),rec[2])
                    records.append(rec)
                for attr,v in collect(records,side//14,model).items():
                    if d==11:
                        if side==784:
                            np.testing.assert_array_equal(v,old[name+"."+attr])
                        elif attr in ("s","point","ix"):
                            prev=check[prefix+attr]
                            np.testing.assert_array_equal(v[:len(prev)],prev)
                    if attr in ("s","point","ix") or fold==0:
                        out[prefix+attr]=v
                checks.append(dict(product=p,arm=name,fold=fold,items=len(query),replayed=len(query) if d==11 else 0,
                                   sparse=len(query) if fold==0 else 0))
    save(p+".json",dict(ids=ids,members=ref))
    np.savez_compressed(OUT/(p+".npz"),**out)
    print(p,side,len(checks),flush=True)
    return checks


def early(p,source,info,blend,stages,taps,probe):
    rows,h,rest,refs=data(info["pool"],p,info["fold"])
    meta=read(source,p+".json")
    assert meta==dict(ids=[r["id"] for r in rows+h],refs=[r["id"] for r in refs],rest=[r["id"] for r in rest])
    assert read(blend,p+".json")==dict(meta,observed=meta["ids"]+meta["rest"])
    items=rows+h+rest
    if probe:
        items=items[:23]
    banks=build(stages,taps,[device_rgb(load_rgb(r)) for r in refs])
    tab=grid(784)
    model=head(info["fit"],p)
    values={r:[] for r in stages}
    out={}
    with np.load(parent_file(source,p+".npz")) as f,np.load(parent_file(blend,p+".npz")) as base:
        ranks=np.argsort(-f["aligned"][:len(items)],axis=1,kind="stable")
        for row,rank in zip(items,ranks,strict=True):
            expired()
            img=device_rgb(load_rgb(row))
            for r,stage in stages.items():
                z,h,ix=upload(stage,img)
                np.testing.assert_array_equal(ix.cpu().numpy(),expected(rank,r.k))
                values[r].append(observe(z,h,banks[r][0],tab))
        for r,records in values.items():
            attrs=collect(records,56,model)
            support=banks[r][1].cpu().numpy().astype(np.uint16)
            if r.k!=294:
                np.testing.assert_array_equal(support,f[Route(784,11,3,11,r.k,r.rep).name+".support"])
            if r.k==392 and r.rep=="mean":
                for k,v in attrs.items():
                    np.testing.assert_array_equal(v,base[f"b{r.stop}."+k][:len(items)])
            for k,v in dict(**attrs,support=support).items():
                out[r.name+"."+k]=v
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(meta,observed=[r["id"] for r in items]))
    print(p,len(items),len(stages),flush=True)
    return [dict(product=p,arm=r.name,fold=info["fold"],items=len(items),replayed=len(items) if r.k==392 and r.rep=="mean" else 0)
            for r in stages]


@torch.inference_mode()
def main():
    probe="probe" in sys.argv
    ps=parents()
    info=read(ps[0])
    side=int(sys.argv[1])
    assert not info["probe"] and side in (0,672,784)
    prepare(side or 784)
    tower=Small(info["asset"])
    tests=P[:1] if probe else P
    if side:
        jobs=ps[:8]
        assert [read(j)["fold"] for j in jobs]==list(range(8))
        program=Several(tower,side,(3,)+DEPTHS)
        checks=[z for p in tests for z in native(p,info,jobs,ps[8],tower,program,probe)]
        routes=tuple(Route(side,d) for d in DEPTHS)
    else:
        jobs=ps[:1]
        assert read(ps[1])["source"]==ps[0] and not read(ps[1])["probe"]
        routes=supplement() if "supplement" in sys.argv else compressed()
        stages,taps=programs(tower,routes)
        checks=[z for p in tests for z in early(p,ps[0],info,ps[1],stages,taps,probe)]
    table("by.csv",checks)
    save("summary.json",dict(assets=info["asset"],sources=jobs,fold=-1 if side else info["fold"],side=side or 784,
        fit=info["fit"],pool=info["pool"],probe=probe,routes={r.name:asdict(r) for r in routes},
        replayed=sum(v["replayed"] for v in checks),peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()

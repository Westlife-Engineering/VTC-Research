"""D74. Which support row identities do not survive a fixed physical row budget?"""
from __future__ import annotations

from pathlib import Path
import os
import sys
import csv
import numpy as np
import torch
from safetensors import safe_open

from control import E,R,put,get,digest,sha
from runio import grouped,rows,sha_tensor
import direction_bank as base

METHODS=("random","random_quota","vote","vote_quota")
BUDGET=8*576
K=base.K


def config():
    return dict(name="D74",parents=["R00a1","D71"],pred=[],kind="analysis",
                samples=["support"],decision="records/R74.md",program="vote_bank.py",
                methods=list(METHODS),seed=42,budget=BUDGET,neighbors=K,threads=4,
                code=["direction_bank.py","direction_bank.cpp","DIRECTION_BANK.md","refs.py","minimal.py",
                      "frontend.py","test_direction_bank.py","test_vote_bank.py","VOTE_BANK.md"],
                reserve_bytes=100_000_000,outputs=["orders.json","products.csv","summary.json","audit.json"])


def quota(rank,n,cells,budget):
    """rank is the inverse permutation. Break all ties before splitting the image groups."""
    if n<2 or not 0<budget<=n*cells or budget%n or rank.shape!=(n*cells,):
        raise ValueError("invalid quota")
    ids=np.argsort(rank.reshape(n,cells),axis=1,kind="stable")[:,:budget//n]
    return np.sort((ids+cells*np.arange(n)[:,None]).ravel())


def choose(votes,ids,cells,budget):
    n=len(ids)
    if len(set(ids))!=n or votes.shape!=(n*cells,) or votes.dtype.kind not in "iu" or votes.min()<0:
        raise ValueError("invalid votes")
    seed=int(digest([42,"R74",ids]),16)
    rng=np.random.Generator(np.random.PCG64(seed))
    random=rng.permutation(n*cells)
    voted=np.argsort(-votes.astype(np.int64),kind="stable")
    result={}
    for name,order in (("random",random),("vote",voted)):
        rank=np.empty_like(order)
        rank[order]=np.arange(len(rank))
        result[name]=np.sort(order[:budget])
        result[name+"_quota"]=quota(rank,n,cells,budget)
    assert list(result)==list(METHODS)
    return result


def nearest(d):
    """Indices for the stable top ten. Retain the smallest row numbers at kth-place ties."""
    if d.ndim!=2 or d.shape[1]<K or d.dtype!=np.float32 or (np.isnan(d)).any() or d.min()<0:
        raise ValueError("invalid distance")
    cutoff=np.partition(d,K-1,axis=1)[:,K-1]
    if not np.isfinite(cutoff).all():
        raise ValueError("too few donors")
    eligible=d<=cutoff[:,None]
    count=eligible.sum(1)
    assert (count>=K).all()
    ties=np.where(count>K)[0]
    for j in ties:
        equal=np.flatnonzero(d[j]==cutoff[j])
        eligible[j,equal[-int(count[j]-K):]]=False
    chosen=np.nonzero(eligible)[1].reshape(len(d),K)
    order=np.argsort(np.take_along_axis(d,chosen,axis=1),axis=1,kind="stable")
    return np.take_along_axis(chosen,order,axis=1),len(ties)


def lookup(g,pos,block=192):
    pos=np.asarray(pos)
    if pos.dtype.kind not in "iu" or pos.ndim!=1 or len(pos)<K or pos.min()<0 or pos.max()>=len(g.q) or not np.all(pos[1:]>pos[:-1]):
        raise ValueError("row identity registry")
    result=np.empty((len(g.q),K),np.int32)
    ties=0
    for start in range(0,len(g.q),block):
        q=g.q[start:start+block]
        d=base._dist(g.g[q[:,None],pos[None,:]])
        d[q[:,None]//g.cells==pos[None,:]//g.cells]=np.inf
        ix,n=nearest(d)
        result[q]=pos[ix]
        ties+=n
        for i in np.flatnonzero(np.isin(q,g.audit_rows)):
            assert np.array_equal(np.argsort(d[i],kind="stable")[:K],ix[i])
    assert np.all(result//g.cells!=g.q[:,None]//g.cells)
    return result,ties


def direct(g,ix):
    """FP64 raw-vector calculation in fixed order. The support ranking uses FP32 distances."""
    x=torch.from_numpy(g.x)
    ids=torch.from_numpy(ix.astype(np.int64,copy=False))
    v=torch.zeros_like(x)
    for j in range(K):
        v.add_(x.index_select(0,ids[:,j]))
    v.mul_(-1./K).add_(x)
    bad=torch.linalg.vector_norm(v,dim=1)<base.EPS
    v[bad]=x[bad]
    v.div_(torch.linalg.vector_norm(v,dim=1,keepdim=True))
    assert torch.isfinite(v).all()
    return v,int(bad.sum())


def measure(g,pos,votes,y):
    ix,ties=lookup(g,pos)
    full=g.lists[:,:K]
    found=(full[:,:,None]==ix[:,None,:]).any(-1)
    keep=np.zeros(len(g.q),bool)
    keep[pos]=True
    assert np.array_equal(found,keep[full])
    z,fallback=direct(g,ix)
    err=(1.-(y*z).sum(1).clamp(-1.,1.)).numpy()
    r=g.audit_rows
    alt=(base._direction(g.x,r,full[r])*base._direction(g.x,r,ix[r])).sum(axis=1)
    gap=float(np.abs(err[r]-(1.-alt)).max())
    assert gap < 1.e-9
    same=found.sum(1)
    assert same.sum()==votes[pos].sum()
    first=base._dist(g.g[g.q,ix[:,0]])
    initial=g.nearest.min(1)
    assert (first>=initial).all()
    threshold=votes[pos].min()
    owners=np.bincount(pos//g.cells,minlength=g.n)
    metrics=dict(rows=len(g.q),slots=full.size,retained=int(same.sum()),first_same=int((full[:,0]==ix[:,0]).sum()),
                 none_ten=int((same==0).sum()),all_ten=int((same==K).sum()),rank_same=int((full==ix).sum()),
                 first_excess=float((first-initial).mean(dtype=np.float64)),kth_ties=int(ties),
                 mean_error=float(err.mean()),p95_error=float(np.percentile(err,95)),max_error=float(err.max()),
                 direct_gap=gap,fallback=fallback,min_quota=int(owners.min()),max_quota=int(owners.max()),
                 hit_images=int((owners>0).sum()),least_votes=int(threshold),retained_at_min=int((votes[pos]==threshold).sum()),
                 neighbors_sha=base._sha(ix))
    return metrics


def boundary(votes,kept,n,cells,method):
    if not method.startswith("vote"):
        return dict(boundary_rows=0,boundary_selected=0,boundary_ambiguous=0)
    groups=np.arange(len(votes))//cells if method.endswith("quota") else np.zeros(len(votes),int)
    totals=[0,0,0]
    for i in range(n if method.endswith("quota") else 1):
        ids=kept[groups[kept]==i]
        u=votes[ids].min()
        x=int(np.count_nonzero((groups==i)&(votes==u)))
        y=int(np.count_nonzero(votes[ids]==u))
        assert (votes[groups==i]>u).sum()+y==len(ids)
        assert all(j in ids for j in np.flatnonzero((groups==i)&(votes==u))[:y])
        totals=[totals[0]+x,totals[1]+y,totals[2]+int(y<x)]
    return dict(zip(("boundary_rows","boundary_selected","boundary_ambiguous"),totals,strict=True))


def analyze(key,group,old,check_stop):
    from frontend import unit_rows
    ids=[r["id"] for r in group]
    n=len(ids)
    assert old["n"]==n and n==(12 if key=="MVTec/toothbrush" else 32)
    assert old["ordered_id_hash"]==digest(ids) and all(not r["label"] and r["role"]=="support" for r in group)
    folder=R/"bank"/key
    assert old["stamp"]==sha(folder/"verified.json")
    bank=get(folder/"verified.json")
    assert [v["id"] for v in bank["refs"]]==ids
    with safe_open(folder/"bank.safetensors",framework="pt",device="cpu") as f:
        raw=f.get_tensor("merger")
        assert raw.dtype==torch.bfloat16 and raw.shape==(n*576,3584)
        assert sha_tensor(raw)==old["merger_sha"]==bank["fields"]["merger"]["sha"]
        g=base.Geometry(unit_rows(raw))
        assert g.threads==4 and base._sha(g.lists)==old["ranking_sha"]
        full=g.lists[:,:K]
        assert base._sha(full)==old["top_sha"]
        votes=np.bincount(full.ravel(),minlength=len(g.q))
        assert votes.reshape(n,576).sum(1).tolist()==old["votes"]
        y,bad=direct(g,full)
        plans=choose(votes,ids,576,BUDGET)
        control=old["methods"]["identity"]
        subset=(np.asarray(control["indices"])[:,None]*576+np.arange(576)).ravel()
        checks=measure(g,subset,votes,y)
        assert checks["neighbors_sha"]==control["metrics"]["slots_sha"]
        assert abs(checks["mean_error"]-control["metrics"]["mean_error"])<1.e-9
        assert checks["retained"]==control["metrics"]["retained"]
        ds,p=key.split("/")
        desc,table={},[]
        for method,pos in plans.items():
            check_stop()
            metrics=measure(g,pos,votes,y)
            metrics.update(boundary(votes,pos,n,576,method))
            sub=raw.index_select(0,torch.from_numpy(pos))
            assert sub.nbytes==33030144 and pos.dtype==np.int64
            if method.endswith("quota"):
                assert metrics["min_quota"]==metrics["max_quota"]==BUDGET//n
            desc[method]=dict(positions=pos.tolist(),positions_sha=base._sha(pos),merger_sha=sha_tensor(sub),
                              raw_bytes=sub.nbytes,metrics=metrics)
            table.append(dict(dataset=ds,product=p,n=n,method=method,**metrics))
        total={m:v["metrics"]["retained"] for m,v in desc.items()}
        assert total["vote"]>=max(total.values()) and total["vote"]>=checks["retained"]
        assert total["vote_quota"]>=total["random_quota"]
        return dict(stamp=old["stamp"],merger_sha=old["merger_sha"],ordered_id_hash=old["ordered_id_hash"],
                    n=n,full_fallback=bad,votes_sha=base._sha(votes),unused=int((votes==0).sum()),
                    identity_error=checks["mean_error"],methods=desc),table


def main(src):
    from study import info,manifest,path_for,check_stop
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and not torch.cuda.is_initialized()
    state=get(src)
    cfg=state["config"]
    assert cfg==config() and state["name"]=="D74"
    assert state["samples"]=={"support":sha(manifest("support"))}
    for j,tag in enumerate(cfg["parents"]):
        root,f,st,_=info(tag)
        assert root.name==state["parents"][j] and st["receipt"]==state["receipts"][tag]
        assert f["samples"]==state["samples"]
    prior=get(path_for("D71","out/summary.json"))
    assert prior["binary"]==sha(base.LIB)
    for name in ("direction_bank.py","direction_bank.cpp","frontend.py","runio.py"):
        assert prior["sources"][name]==state["code"][name]
    parent=get(path_for("D71","out/orders.json"))
    groups=grouped(rows(["support"]))
    assert set(groups)==set(parent) and len(parent)==27
    torch.set_num_threads(4)
    book,table={},[]
    with torch.no_grad(),torch.autocast(device_type="cpu",enabled=False):
        for key,group in groups.items():
            check_stop()
            book[key],items=analyze(key,group,parent[key],check_stop)
            table.extend(items)
            print(key, [r["retained"] for r in items],flush=True)
    out=src.parent/"out"
    out.mkdir()
    put(out/"orders.json",book,new=True)
    assert get(out/"orders.json")==book and len(table)==4*27
    with (out/"products.csv").open("x",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator="\n")
        wr.writeheader()
        wr.writerows(table)
    assert sha(base.LIB)==prior["binary"] and not torch.cuda.is_initialized()
    put(out/"summary.json",dict(arms=METHODS,seed=42,threads=torch.get_num_threads(),binary=prior["binary"],
        products=len(book),rows=sum(len(q) for q in groups.values())*576,control_checks=27,
        budget=BUDGET,sha256=sha(out/"orders.json"),max_direct=max(v["direct_gap"] for v in table)),new=True)
    put(out/"audit.json",dict(parents=state["receipts"],samples=state["samples"],
                              outputs={p.name:sha(p) for p in out.iterdir()}),new=True)


if __name__=="__main__":main(Path(sys.argv[1]))

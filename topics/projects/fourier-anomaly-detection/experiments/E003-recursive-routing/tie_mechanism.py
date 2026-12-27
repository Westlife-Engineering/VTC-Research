"""D81. Matched pairs with an identical pooled multiset of selected rows."""
from pathlib import Path
import csv
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

from control import R,get,put,digest,sha
import direction_bank as db
from frontend import unit_rows
from runio import grouped,rows,sha_tensor
from vote_bank import BUDGET,lookup,direct
from tie_pairs import METHODS,PAIRS,plans,decomposition


def config():
    return dict(name="D81",kind="analysis",program="tie_mechanism.py",parents=["D71","D77"],pred=[],
                samples=["support"],decision="records/D81.md",reserve_bytes=100_000_000,
                methods=list(METHODS),threads=4,budget=BUDGET,neighbors=db.K,seed=42,
                code=["tie_pairs.py","test_tie_pairs.py","test_tie_mechanism.py","TIE_PAIRS.md",
                      "tie_bank.py","tie_cover.py","test_direction_bank.py",
                      "vote_bank.py","direction_bank.py","direction_bank.cpp","frontend.py","minimal.py",
                      "VOTE_BANK.md","DIRECTION_BANK.md","refs.py"],
                outputs=["orders.json","summary.json","products.csv","strata.csv","pairs.csv","audit.json"])


def statistics(g,full,pos,y):
    ix,ties=lookup(g,pos)
    seen=np.zeros(len(g.q),bool)
    seen[pos]=True
    hits=seen[full]
    assert np.array_equal(hits,(full[:,:,None]==ix[:,None,:]).any(axis=2))
    rank=(full==ix)
    assert np.array_equal(rank,np.logical_and.accumulate(hits,axis=1))
    v=decomposition(g.x,full,ix)
    assert set(v)=={"err","norm","a","b","bad"}
    assert all(x.shape==g.q.shape for x in v.values())
    assert v["bad"].dtype==bool and np.array_equal(v["bad"],np.isnan(v["a"]))
    assert np.array_equal(v["bad"],np.isnan(v["b"]))
    assert np.isfinite(v["norm"]).all() and np.isfinite(v["err"]).all()
    checked=g.audit_rows
    reference=db._direction(g.x,checked,ix[checked])
    err=1.-np.clip(np.einsum("ij,ij->i",reference,y[checked].numpy()),-1,1)
    assert np.max(abs(err-v["err"][checked]))<1.e-9
    return dict(**v,hits=hits,prefix=rank.sum(1),count=hits.sum(1),ix=ix,ties=ties)


def summarize(val,origin,mask):
    use=mask&~val["bad"]
    h=val["count"][mask]
    delta=val["err"][mask]-origin["err"][mask]
    assert abs(float(delta.sum()))<=2.*len(h)
    return dict(cells=int(mask.sum()),valid=int(use.sum()),hits=int(h.sum()),none_ten=int((h==0).sum()),
                all_ten=int((h==10).sum()),first_same=int(val["hits"][mask,0].sum()),
                rank_same=int(val["prefix"][mask].sum()),other_prefix=int(val["prefix"][mask][h<10].sum()),
                error=float(val["err"][mask].sum()),delta=float(delta.sum()),
                changed=int((val["ix"][mask]!=origin["ix"][mask]).any(1).sum()),
                higher=int((delta>1.e-12).sum()),lower=int((delta< -1.e-12).sum()),
                norm=float(val["norm"][use].sum()),parallel=float(val["a"][use].sum()),
                orthogonal_sq=float(val["b"][use].sum()),
                absolute_orthogonal_sq=float((val["b"][use]*val["norm"][use]**2).sum()))


def masks(g,side,o,r):
    query=g.q%g.cells
    v=query//side
    u=query%side
    n=len(g.q)
    matching=(o["hits"]==r["hits"]).all(1)
    changes=r["count"]-o["count"]
    identical=(o["ix"]==r["ix"]).all(1)
    assert not (identical&~matching).any()
    assert np.allclose(o["err"][identical],r["err"][identical],rtol=0,atol=1.e-14)
    low=np.zeros(n,bool)
    low[np.argsort(o["norm"],kind="stable")[:n//2]]=True
    out=dict(all=np.ones(n,bool),top=v<side//2,bottom=v>=side//2,left=u<side//2,right=u>=side//2,
             identical=identical,substituted=matching&~identical,exchanged=~matching&(changes==0),
             more=changes>0,fewer=changes<0,low_norm=low,high_norm=~low)
    out.update({f"row_{i:02d}":v==i for i in range(side)})
    for group in (["identical","substituted","exchanged","more","fewer"],
                  ["top","bottom"],["left","right"],["low_norm","high_norm"]):
        assert np.all(np.sum([out[k] for k in group],axis=0)==1)
    return out


def experiment(g,ids,prior,budget,side,check_stop):
    assert side**2==g.cells and budget%len(ids)==0
    full=g.lists[:,:10]
    votes=np.bincount(full.ravel(),minlength=len(g.q))
    assert db._sha(votes)==prior["votes_sha"]
    before=prior["methods"]
    o,r=[np.asarray(before[m]["positions"],np.int64) for m in METHODS[:2]]
    pos=plans(o,r,votes,ids,g.cells,side)
    assert tuple(pos)==tuple(METHODS)
    combined=np.sort(np.r_[o,r])
    y,_=direct(g,full)
    stats,records,items,parts,pairs={},{},[],[],[]
    for m,p in pos.items():
        check_stop()
        assert len(p)==budget and p.dtype==np.int64 and p[0]>=0 and p[-1]<len(g.q) and np.all(np.diff(p)>0)
        quota=budget//len(ids)
        assert np.all(p.reshape(g.n,quota)//g.cells==np.arange(g.n)[:,None])
        assert np.array_equal(np.sort(votes[p].reshape(g.n,quota),1),np.sort(votes.reshape(g.n,-1),1)[:,-quota:])
        s=stats[m]=statistics(g,full,p,y)
        assert np.array_equal(s["norm"],stats["origin"]["norm"])
        assert s["count"].sum()==votes[p].sum()
        records[m]=dict(positions=p.tolist(),positions_sha=db._sha(p),neighbors_sha=db._sha(s["ix"]))
        if m in ("origin","reverse"):
            ref=before[m]
            assert all(ref[k]==v for k,v in records[m].items())
            assert ref["kth_ties"]==s["ties"]
            assert abs(ref["metrics"]["mean_error"]-s["err"].mean())<1.e-11
            assert abs(ref["metrics"]["p95_error"]-np.percentile(s["err"],95))<1.e-11
    cohorts=masks(g,side,stats["origin"],stats["reverse"])
    for m,s in stats.items():
        p=pos[m]
        for subset,mask in cohorts.items():
            v=summarize(s,stats["origin"],mask)
            parts.append(dict(method=m,subset=subset,**v))
            if subset=="all":
                if m in ("origin","reverse"):
                    a=before[m]["metrics"]
                    assert a["retained"]==v["hits"]
                    assert all(a[k]==v[k] for k in ("first_same","none_ten","all_ten","rank_same"))
                unique=p[~np.isin(p,np.intersect1d(o,r))]
                grid=unique%g.cells
                items.append(dict(method=m,**v,exclusive=len(unique),top=int((grid//side<side//2).sum()),
                                  left=int((grid%side<side//2).sum()),ties=s["ties"],
                                  p95=float(np.percentile(s["err"],95)),mean_error=float(s["err"].mean())))
    left,right=stats["origin"],stats["reverse"]
    base=(left["err"]+right["err"])*.5
    available=left["hits"].astype(np.int8)+right["hits"]
    for a,b in PAIRS:
        x,z=stats[a],stats[b]
        assert np.array_equal(np.sort(np.r_[pos[a],pos[b]]),combined)
        assert np.array_equal(available,x["hits"].astype(np.int8)+z["hits"])
        contrast=base-(x["err"]+z["err"])*.5
        for subset,mask in cohorts.items():
            pairs.append(dict(first=a,second=b,subset=subset,cells=int(mask.sum()),
                              shared=len(np.intersect1d(pos[a],pos[b])),
                              gain=float(contrast[mask].sum()),favorable=int((contrast[mask]>1.e-12).sum()),
                              adverse=int((contrast[mask]< -1.e-12).sum())))
    return records,items,parts,pairs


def analyze(key,group,old,prior,check_stop):
    ids=[r["id"] for r in group]
    assert len(set(ids))==len(ids)==old["n"]==prior["n"]==(12 if key=="MVTec/toothbrush" else 32)
    assert all(r["role"]=="support" and r["official"]=="train" and not r["label"] for r in group)
    assert digest(ids)==old["ordered_id_hash"]==prior["ordered_id_hash"]
    folder=R/"bank"/key
    assert old["stamp"]==prior["stamp"]==sha(folder/"verified.json")
    registry=get(folder/"verified.json")
    assert [x["id"] for x in registry["refs"]]==ids
    with safe_open(folder/"bank.safetensors",framework="pt",device="cpu") as f:
        raw=f.get_tensor("merger")
        assert raw.shape==(len(ids)*576,3584) and raw.dtype==torch.bfloat16
        assert sha_tensor(raw)==old["merger_sha"]==prior["merger_sha"]==registry["fields"]["merger"]["sha"]
        g=db.Geometry(unit_rows(raw))
        assert g.threads==4 and db._sha(g.lists)==old["ranking_sha"] and db._sha(g.lists[:,:10])==old["top_sha"]
        methods,items,parts,pairs=experiment(g,ids,prior,BUDGET,24,check_stop)
    item={k:prior[k] for k in ("n","stamp","merger_sha","ordered_id_hash","votes_sha")}
    ds,p=key.split("/")
    return dict(**item,methods=methods),[[dict(dataset=ds,product=p,**r) for r in q] for q in (items,parts,pairs)]


def main(src):
    from study import path_for,info,manifest,check_stop
    state=get(src)
    assert state["name"]=="D81" and state["config"]==config()
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and not torch.cuda.is_initialized()
    assert state["samples"]=={"support":sha(manifest("support"))}
    for j,tag in enumerate(state["config"]["parents"]):
        root,f,st,_=info(tag)
        assert state["parents"][j]==root.name and st["receipt"]==state["receipts"][tag]
        assert state["samples"]==f["samples"]
        assert sha(db.LIB)==get(path_for(tag,"out/summary.json"))["binary"]
        for name in ("direction_bank.py","direction_bank.cpp","frontend.py","runio.py"):
            assert f["code"][name]==state["code"][name]
    assert f["code"]["vote_bank.py"]==state["code"]["vote_bank.py"]
    old,prior=[get(path_for(k,"out/orders.json")) for k in ("D71","D77")]
    groups=grouped(rows(["support"]))
    assert old.keys()==prior.keys()==groups.keys() and len(groups)==27
    torch.set_num_threads(4)
    book,tables={},[[],[],[]]
    with torch.no_grad(),torch.autocast(device_type="cpu",enabled=False):
        for key,group in groups.items():
            check_stop()
            book[key],out=analyze(key,group,old[key],prior[key],check_stop)
            for target,part in zip(tables,out,strict=True):target.extend(part)
            print(key,[round(r["mean_error"],6) for r in out[0]],flush=True)
    assert [len(x) for x in tables]==[216,216*36,108*36]
    out=src.parent/"out"
    out.mkdir()
    put(out/"orders.json",book,new=True)
    assert get(out/"orders.json")==book
    for name,data in zip(("products","strata","pairs"),tables,strict=True):
        with (out/(name+".csv")).open("x",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    put(out/"summary.json",dict(methods=METHODS,products=27,controls=54,binary=sha(db.LIB),
        orders_sha=sha(out/"orders.json"),support_rows=844*576,inputs=state["code"]),new=True)
    put(out/"audit.json",dict(parents=state["receipts"],samples=state["samples"],
                              outputs={p.name:sha(p) for p in out.iterdir()}),new=True)


if __name__=="__main__":main(Path(sys.argv[1]))

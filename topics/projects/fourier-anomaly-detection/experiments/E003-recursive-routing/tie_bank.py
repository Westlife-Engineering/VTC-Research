"""D77. Within-donor vote-boundary exchange under identical exact slot budgets."""
from pathlib import Path
import csv
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

from control import E,R,get,put,digest,sha
import direction_bank as db
from frontend import unit_rows
from runio import grouped,rows,sha_tensor
from vote_bank import BUDGET,direct,lookup
from tie_cover import METHODS,choose


def config():
    return dict(name="D77",kind="analysis",program="tie_bank.py",parents=["D71","D74"],pred=[],
                samples=["support"],decision="records/D77.md",reserve_bytes=100_000_000,
                methods=list(METHODS),threads=4,budget=BUDGET,neighbors=db.K,
                code=["tie_cover.py","test_tie_cover.py","test_tie_bank.py","TIE_COVER.md",
                      "vote_bank.py","direction_bank.py","direction_bank.cpp","frontend.py","minimal.py",
                      "VOTE_BANK.md","DIRECTION_BANK.md","refs.py"],
                outputs=["orders.json","summary.json","products.csv","changes.csv","audit.json"])


def assess(g,ix,full,y,pos):
    kept=np.zeros(len(g.q),bool)
    kept[pos]=True
    availability=kept[full]
    assert np.array_equal(availability,(full[:,:,None]==ix[:,None,:]).any(2))
    z,bad=direct(g,ix)
    err=(1.-(z*y).sum(1).clamp(-1.,1.)).numpy()
    r=g.audit_rows
    expected=1.-(db._direction(g.x,r,full[r])*db._direction(g.x,r,ix[r])).sum(1)
    gap=float(np.abs(err[r]-expected).max())
    assert gap<1.e-9
    return dict(hits=availability.sum(1),err=err,same_first=full[:,0]==ix[:,0],
                rank=(full==ix).sum(1),fallback=bad,gap=gap)


def describe(current,base,subset):
    n=int(subset.sum())
    if not n:return dict(cells=0)
    h=current["hits"][subset]
    h0=base["hits"][subset]
    err=current["err"][subset]
    ref=base["err"][subset]
    delta=err-ref
    assert np.isfinite(delta).all()
    return dict(cells=n,retained=int(h.sum()),first_same=int(current["same_first"][subset].sum()),
                rank_same=int(current["rank"][subset].sum()),none_ten=int((h==0).sum()),all_ten=int((h==10).sum()),
                mean_error=float(err.mean()),p95_error=float(np.percentile(err,95)),max_error=float(err.max()),
                mean_delta=float(delta.mean()),p95_delta=float(np.percentile(err,95)-np.percentile(ref,95)),
                zero_relief=int(((h>0)&(h0==0)).sum()),zero_new=int(((h==0)&(h0>0)).sum()),
                higher=int((delta>0).sum()),lower=int((delta<0).sum()),
                fewer=int((h<h0).sum()),more=int((h>h0).sum()))


def experiment(g,ids,budget,check_stop):
    n,c=g.n,g.cells
    full=g.lists[:,:10]
    votes=np.bincount(full.ravel(),minlength=n*c)
    per=budget//n
    cut=np.partition(votes.reshape(n,c),-per,axis=1)[:,-per]
    strict=votes>np.repeat(cut,c)
    initial_zero=~strict[full].any(1)
    plans=choose(full,ids,c,budget)
    assert list(plans)==list(METHODS) and METHODS[0]=="origin"
    y,bad=direct(g,full)
    details,changes={},[]
    for m in METHODS:
        check_stop()
        p,diag=plans[m]["positions"],plans[m]["diagnostic"]
        assert p.dtype==np.int64 and p.size==budget and 0<=p[0]<p[-1]<len(votes) and np.all(p[1:]>p[:-1])
        chosen=p.reshape(n,per)
        assert np.all(chosen//c==np.arange(n)[:,None])
        assert np.all(np.sort(votes[chosen],axis=1)==np.sort(votes.reshape(n,c),axis=1)[:,-per:])
        assert int(initial_zero.sum())==diag["initial_zero"]
        ix,ties=lookup(g,p)
        values=assess(g,ix,full,y,p)
        if m=="origin":origin=values
        h,h0=values["hits"],origin["hits"]
        sets={"all":np.ones(len(h),bool),"initial_zero":initial_zero,"strict_hit":~initial_zero,
              "relieved":(h>0)&(h0==0),"lost":(h==0)&(h0>0),"zero_both":(h==0)&(h0==0),
              "hit_both":(h>0)&(h0>0)}
        summaries={k:describe(values,origin,v) for k,v in sets.items()}
        s=summaries["all"]
        assert s["retained"]==diag["retained"]==int(votes[p].sum())
        assert s["none_ten"]==diag["none_ten"] and s["all_ten"]==diag["all_ten"]
        assert np.bincount(h,minlength=11).tolist()==diag["hist"]
        assert s["zero_relief"]-s["zero_new"]==int((h0==0).sum())-s["none_ten"]
        assert sum(summaries[k]["cells"] for k in ("relieved","lost","zero_both","hit_both"))==len(g.q)
        assert not ((h==0)&~initial_zero).any()
        details[m]=dict(positions=p.tolist(),positions_sha=db._sha(p),neighbors_sha=db._sha(ix),
                        diagnostic=diag,metrics=s,kth_ties=ties,fallback=values["fallback"],direct_gap=values["gap"])
        changes.extend(dict(method=m,subset=k,**v) for k,v in summaries.items())
    return details,changes,bad


def analyze(key,group,old,prior,check_stop):
    ids=[r["id"] for r in group]
    n=len(ids)
    assert n==old["n"]==prior["n"]==(12 if key=="MVTec/toothbrush" else 32)
    assert all(r["role"]=="support" and r["official"]=="train" and not r["label"] for r in group)
    assert digest(ids)==old["ordered_id_hash"]==prior["ordered_id_hash"]
    folder=R/"bank"/key
    assert old["stamp"]==prior["stamp"]==sha(folder/"verified.json")
    registry=get(folder/"verified.json")
    assert [x["id"] for x in registry["refs"]]==ids
    ds,p=key.split("/")
    with safe_open(folder/"bank.safetensors",framework="pt",device="cpu") as f:
        raw=f.get_tensor("merger")
        assert raw.shape==(n*576,3584) and raw.dtype==torch.bfloat16
        assert sha_tensor(raw)==old["merger_sha"]==prior["merger_sha"]==registry["fields"]["merger"]["sha"]
        g=db.Geometry(unit_rows(raw))
        assert db._sha(g.lists)==old["ranking_sha"] and db._sha(g.lists[:,:10])==old["top_sha"]
        assert g.threads==4 and db._sha(np.bincount(g.lists[:,:10].ravel(),minlength=len(raw)))==prior["votes_sha"]
        methods,changes,bad=experiment(g,ids,BUDGET,check_stop)
        assert bad==prior["full_fallback"]
        table=[]
        for name,item in methods.items():
            v=item["diagnostic"]
            sub=raw.index_select(0,torch.tensor(item["positions"],dtype=torch.int64))
            item.update(merger_sha=sha_tensor(sub),raw_bytes=sub.nbytes)
            assert sub.nbytes==33030144
            terms=("initial_zero","coverable_zero","covered_zero","boundary_rows","boundary_selected",
                   "boundary_ambiguous","strict_rows","changed_vs_origin")
            row=dict(dataset=ds,product=p,n=n,method=name,**item["metrics"],**{k:v[k] for k in terms})
            ref=prior["methods"]["vote_quota"]
            if name=="origin":
                assert all(item[k]==ref[k] for k in ("positions","positions_sha","raw_bytes","merger_sha"))
                assert item["neighbors_sha"]==ref["metrics"]["neighbors_sha"]
                for k in ("retained","first_same","none_ten","all_ten","rank_same","boundary_rows",
                          "boundary_selected","boundary_ambiguous","mean_error","p95_error","max_error"):
                    assert abs(row[k]-ref["metrics"][k])<=1.e-12,(key,k,row[k],ref["metrics"][k])
            assert row["retained"]==ref["metrics"]["retained"]
            table.append(row)
        item={k:prior[k] for k in ("n","stamp","merger_sha","ordered_id_hash","votes_sha")}
        return dict(**item,methods=methods),table,[dict(dataset=ds,product=p,**r) for r in changes]


def main(src):
    from study import path_for,info,manifest,check_stop
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and not torch.cuda.is_initialized()
    state=get(src)
    assert state["name"]=="D77" and state["config"]==config()
    assert state["samples"]=={"support":sha(manifest("support"))}
    for j,tag in enumerate(state["config"]["parents"]):
        root,f,st,_=info(tag)
        assert state["parents"][j]==root.name and st["receipt"]==state["receipts"][tag]
        assert state["samples"]==f["samples"]
        assert sha(db.LIB)==get(path_for(tag,"out/summary.json"))["binary"]
        for name in ("direction_bank.py","direction_bank.cpp","frontend.py","runio.py"):
            assert f["code"][name]==state["code"][name]
    assert f["code"]["vote_bank.py"]==state["code"]["vote_bank.py"]
    old,prior=[get(path_for(k,"out/orders.json")) for k in ("D71","D74")]
    groups=grouped(rows(["support"]))
    assert old.keys()==prior.keys()==groups.keys() and len(groups)==27
    torch.set_num_threads(4)
    book,products,changes={},[],[]
    with torch.no_grad(),torch.autocast(device_type="cpu",enabled=False):
        for key,group in groups.items():
            check_stop()
            book[key],table,parts=analyze(key,group,old[key],prior[key],check_stop)
            products.extend(table)
            changes.extend(parts)
            print(key,[r["none_ten"] for r in table],flush=True)
    assert len(products)==108 and len(changes)==756 and not torch.cuda.is_initialized()
    out=src.parent/"out"
    out.mkdir()
    put(out/"orders.json",book,new=True)
    assert get(out/"orders.json")==book
    for name,data in (("products",products),("changes",changes)):
        with (out/(name+".csv")).open("x",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)),lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    put(out/"summary.json",dict(methods=METHODS,products=27,controls=27,binary=sha(db.LIB),
        orders_sha=sha(out/"orders.json"),support_rows=sum(len(x) for x in groups.values())*576,
        max_direct=max(m["direct_gap"] for r in book.values() for m in r["methods"].values())),new=True)
    put(out/"audit.json",dict(parents=state["receipts"],samples=state["samples"],
                              outputs={p.name:sha(p) for p in out.iterdir()}),new=True)


if __name__=="__main__":main(Path(sys.argv[1]))

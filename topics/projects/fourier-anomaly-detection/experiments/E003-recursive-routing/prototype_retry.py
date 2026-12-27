"""D27a. Regenerate every row first. Deduplicate identical immutable blobs after verification."""
from pathlib import Path
import filecmp
import os
import sys
import torch
import prototype_memory as pm
from control import E,R,sha,get,put
from runio import rows,grouped
from study import INDEX,TASKS,info,check_stop,path_for

OLD="20261226T111035Z-gpu41-21153ef8880f489a81180bd6d33948f8"


def config():
    old=pm.config()
    return dict(old,name="D27a",program="prototype_retry.py",decision="records/D27a.md",
                code=old["code"]+["records/R27.md"],retry_of=OLD)


def main(path):
    state=get(path)
    assert state["config"]==config() and state["run_id"]==path.parent.name
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and not torch.cuda.is_initialized()
    rejected=TASKS/OLD
    memo=get(INDEX/"D27.json")
    assert memo["status"]=="failed" and memo["run_id"]==OLD and memo["receipt"]==sha(rejected/"receipt.json")
    prev=get(rejected/"study.json")
    assert prev["config"]==pm.config() and prev["receipts"]==state["receipts"]
    assert {k for k,h in prev["code"].items() if sha(E/k)!=h}=={"records/R27.md"}
    parent,frozen,receipt,_=info("R00a1")
    orders=path_for("D01","out/orders.json")
    study=get(orders.parent.parent/"study.json")
    assert state["parents"]==[parent.name,orders.parent.parent.name] and study["parents"]==[parent.name]
    assert state["receipts"]==dict(R00a1=receipt["receipt"],D01=sha(orders.parent.parent/"receipt.json"))
    assert state["samples"]==frozen["samples"]==study["samples"] and study["config"]["seed"]==42
    assert sha(parent/"products.json")==get(parent/"review.json")["details"]["banks"]
    index,plans=get(parent/"products.json"),get(orders)
    groups=grouped(rows(["support"]))
    assert len(groups)==27 and groups.keys()==index.keys()==plans.keys() and sum(map(len,groups.values()))==844
    root=path.parent/"out";root.mkdir()
    products={};links=[]
    with torch.no_grad(),torch.autocast(device_type="cpu",enabled=False):
        for name,group in groups.items():
            check_stop()
            desc=pm._product(root,name,group,index[name],plans[name])
            products[name]=desc
            newer=pm._path(root,name)
            old=pm._path(rejected/"out",name)
            if old.is_file() and sha(old)==desc["sha256"] and filecmp.cmp(newer,old,shallow=False):
                temp=newer.with_suffix(".duplicate")
                os.link(old,temp)
                temp.replace(newer)
                assert sha(newer)==desc["sha256"]
                links.append(name)
            print(name,desc["sha256"],flush=True)
    assert not torch.cuda.is_initialized()
    put(root/"summary.json",dict(name="D27",attempt="D27a",retry_of=OLD,seed=42,cap=pm.CAP,products=products,
            parents=state["parents"],orders_sha=sha(orders),deduplicated=links,
            means_bytes=sum(v["means_bytes"] for v in products.values()),
            members_bytes=sum(v["members_bytes"] for v in products.values())),new=True)


if __name__=="__main__":main(Path(sys.argv[1]))

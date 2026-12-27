"""DINO29a. Immutable continuation of the original P1b ordering for six development products."""
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common import ROOT,OUT,PRODUCTS,EXPAND,expired,read_jsonl,save,parent_file
from scorecard import parents,read,table
from blind.guard import PIN,selected
from blind.export import LIMIT,LOOSE,pooled,distance,verify_pair
from roles.data import load_rgb

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"roles"))
from trainfit import (BANK,AUDIT_SHA,HASHES,file_sha256,inputs,checked,digest,SALT,
                      original_support,extension_support,write,IMAGES)
P=PRODUCTS+EXPAND


def select(trainfit):
    audit=ROOT/"roles"/BANK/"a1/audit.jsonl"
    assert file_sha256(audit)==AUDIT_SHA==read(trainfit)["source_audit"]
    assert file_sha256(parent_file(trainfit,"trainfit.jsonl"))==PIN["trainfit"]
    old=read_jsonl(audit)
    locked=dict(HASHES,trainfit=PIN["trainfit"])
    records={}
    for name,pin in locked.items():
        path=ROOT/"roles"/(name+".jsonl")
        assert file_sha256(path)==pin
        records[name]=read_jsonl(path)
    prior={}
    products,pool,taken,_,_,entries,pins=inputs()
    assert set(EXPAND)<=set(products)
    for v in read_jsonl(checked("private/past.jsonl",pins["private/past.jsonl"])):
        key=v["path"].removeprefix("Real-IAD/realiad_1024/")
        if key.split("/")[0] in PRODUCTS:
            prior[key]=v
    before=[v for s in records.values() for v in s]
    occupied={v["group"] for v in before}
    chosen=[]
    stats=[]
    for p in P:
        if p in PRODUCTS:
            rows,inventory,train,cut=original_support(p,prior)
        else:
            rows,inventory,train,cut=extension_support(p,pool,taken,entries,pins)
        candidates=sorted([v for v in old if v["decision"]=="eligible" and v["product"]==p],
                          key=lambda v:digest(SALT+v["group"]))
        assert len(candidates)>=80
        previous=[v for role in ("extra","trainfit") for v in records[role] if v["product"]==p]
        assert [v["group"] for v in candidates[:24]]==[v["group"] for v in previous]
        assert [v["p0_rank"] for v in previous]==list(range(1,25))
        for rank,item in enumerate(candidates[24:80],25):
            group=item["group"]
            v=train[item["rank"]-1]
            assert v["group"]==group and item["rank"]>cut and group not in occupied
            assert v["camera"]=="C1" and group not in taken
            siblings=[w for w in rows if w["group"]==group]
            assert len(siblings)==5 and all(w["e003"]=="train" and w["official_pool"]=="train"
                and w["label"]==0 and w["object_code"]=="OK" and not w["mask_member"] for w in siblings)
            src=inventory[v["image_member"]]
            chosen.append(dict(id=digest(v["id"]),source_id=v["id"],group=group,product=p,
                cohort="initial" if p in PRODUCTS else "expand",role="reservoir",camera="C1",
                official_pool="train",e003=v["e003"],p0_rank=rank,extra_digest=digest(SALT+group),
                old_pool_rank=item["rank"],path=str(IMAGES/v["image_member"]),width=1024,height=1024,
                label=0,tiny=False,mask_path=None,mask_pixels=0,mask_sha256=None,file_sha256=src["sha256"],
                rgb_sha256=src["rgb_sha256"],rgb_schema="rgb_bytes"))
        stats.append(dict(product=p,eligible=len(candidates),previous=24,additional=56,first=25,last=80))
    assert len(chosen)==336
    for key in ("id","group","file_sha256","rgb_sha256","path"):
        values={v[key] for v in chosen}
        assert len(values)==336 and not values.intersection(v[key] for v in before),key
    panel=[r for origin in PIN for r in selected(origin,(ROOT/"roles"/(origin+".jsonl")).read_bytes())]
    more=[v for v in records["visibility"] if v["product"] in P and v["role"]=="hidden"]
    assert len(panel)==746 and len(more)==172
    table("by.csv",stats)
    return chosen,panel+more,locked


def feature(r):
    expired()
    rgb=load_rgb(r)
    from hashlib import sha256
    return sha256(rgb.tobytes()).hexdigest(),pooled(np.asarray(rgb))


def screen(chosen,old):
    rows=chosen+old
    with ThreadPoolExecutor(max_workers=6) as pool:
        values=list(pool.map(feature,rows))
    assert len({v[0] for v in values})==len(rows)
    z=np.stack([v[1] for v in values])
    a,b=distance(z),distance(z-z.mean((1,2),keepdims=True))
    i,j=np.triu_indices(len(z),1)
    i,j=i[i<len(chosen)],j[i<len(chosen)]
    lower=np.minimum(a[i,j],b[i,j])
    idx=np.flatnonzero(lower<=LOOSE+1.e-7)
    details=[]
    for k in idx:
        expired()
        u,v=i[k],j[k]
        raw,centered=verify_pair(rows[u],rows[v])
        assert raw+1.e-7>=a[u,v] and centered+1.e-7>=b[u,v]
        details.append(dict(left=rows[u]["id"],right=rows[v]["id"],role=rows[v]["role"],
           raw=raw,centered=centered,lower=lower[k],strong=bool(min(raw,centered)<=LIMIT)))
    save("screen.json",details)
    return dict(images=len(rows),new_old=len(chosen)*len(old),new_new=len(chosen)*(len(chosen)-1)//2,
                pairs=len(i),minimum=float(lower.min()),verified=len(details),strong=sum(v["strong"] for v in details))


def main():
    bank,trainfit=parents()[:2]
    assert bank==BANK
    chosen,panel,previous=select(trainfit)
    digest=write(OUT/"pool.jsonl",chosen)
    stats=screen(chosen,panel)
    assert stats["pairs"]==stats["new_old"]+stats["new_new"]
    assert not stats["strong"],"review the fixed cohort before use"
    save("summary.json",dict(bank=bank,trainfit=trainfit,previous=previous,source_audit=AUDIT_SHA,
          sha256=digest,products=P,n=len(chosen),first=25,last=80,screen=stats,
          rule="DINO29a continues P1b salted order. Full RMS (raw and centered) checked at block lower bound <=3."))


if __name__=="__main__":
    main()

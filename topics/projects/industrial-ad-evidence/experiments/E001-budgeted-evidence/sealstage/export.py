"""DINO54b. Trusted local custodian. Only approved development and surrogate normal tickets."""
from collections import Counter
from itertools import product
import hmac
import json
import secrets
import numpy as np
from blind.export import screen,PRIVATE
from blind.guard import require,selected,PIN,PRODUCTS,parent,digest,dump
from common import ROOT,OUT,expired,save
from roles.data import load_rgb
from scorecard import parents,table
from sealstage.rules import DEV,SIZES,POOL,POOL_SHA,binary,check_panel

SHIFTS=(-16,-8,-4,0,4,8,16)
OFFSETS=tuple(product(SHIFTS,repeat=2))
ZERO=OFFSETS.index((0,0))


def include():
    # Q6's byte-level selector never deserializes excluded product/role rows.
    rows=[r for name in PIN for r in selected(name,(ROOT/"roles"/(name+".jsonl")).read_bytes()) if r["role"]!="fit"]
    require(len(rows)==650,"development count")
    raw=binary(parent(POOL,"DINO29a"),"pool.jsonl").read_bytes()
    require(digest(raw)==POOL_SHA,"reservoir pin")
    cover={p:[] for p in PRODUCTS}
    for line in raw.splitlines():
        row=json.loads(line)
        p=row["product"]
        require(p in PRODUCTS and row["role"]=="reservoir" and row["camera"]=="C1","donor scope")
        require(row["official_pool"]==row["e003"]=="train" and not row["label"] and not row["mask_pixels"],"donor labels")
        require(row["cohort"]==("initial" if p in PRODUCTS[:2] else "expand"),"cohort")
        cover[p].append(row)
    for p,n in zip(PRODUCTS,SIZES,strict=True):
        require([r["p0_rank"] for r in cover[p]]==list(range(25,81)),"donor coverage")
        rows.extend(cover[p][:n])
    for k in ("group","id","path","file_sha256"):
        require(len({r[k] for r in rows})==len(rows),"duplicate "+k)
    counts=Counter((r["product"],r["role"]) for r in rows)
    for p,n,m in zip(PRODUCTS,DEV,SIZES,strict=True):
        require([counts[p,r] for r in ("extra","trainfit","reservoir","dev")]==[8,16,m,n],"roles")
    return rows


def features(im):
    # RGB integral image; even all-white channel sum < 2^31.
    x=np.zeros((1025,1025,3),np.int32)
    a=np.asarray(im)
    require(a.shape==(1024,1024,3) and a.dtype==np.uint8,"RGB")
    np.cumsum(a,axis=0,dtype=np.int32,out=x[1:,1:])
    np.cumsum(x[1:,1:],axis=1,dtype=np.int32,out=x[1:,1:])
    shifts=[]
    for dy,dx in OFFSETS:
        w=x[32+dy:993+dy:30,32+dx:993+dx:30]
        require(w.shape==(33,33,3),"crop")
        z=w[1:,1:]-w[:-1,1:]-w[1:,:-1]+w[:-1,:-1]
        shifts.append(z.reshape(-1,3))
    return np.stack(shifts).astype(float)/900.


def translation(rows,tokens):
    # A finite screen, not a certificate for arbitrary shifts or crop transforms.
    stats=[];matches=[]
    for p in PRODUCTS:
        ids=[i for i,r in enumerate(rows) if r["product"]==p]
        f=[]
        for j in ids:
            expired()
            f.append(features(load_rgb(rows[j])))
        z=np.stack(f)
        z-=z.mean(2,keepdims=True)
        v=z.reshape(len(z),len(OFFSETS),-1)
        ref=v[:,ZERO].copy()
        count=0
        for k,(dy,dx) in enumerate(OFFSETS):
            if k==ZERO:
                continue
            test=v[:,k].copy()
            sq=((ref**2).sum(1)[:,None]+(test**2).sum(1)-2*(ref@test.T))/ref.shape[1]
            i,j=np.where(np.triu(sq<=(1.5+1.e-7)**2,1))
            count+=len(i)
            require(count<=2048,"excess shift candidates")
            for u,w in zip(i,j,strict=True):
                expired()
                a,b=ids[u],ids[w]
                x=np.asarray(load_rgb(rows[a]))[32:992,32:992].astype(float)
                y=np.asarray(load_rgb(rows[b]))[32+dy:992+dy,32+dx:992+dx].astype(float)
                diff=x-y
                rms=float(np.sqrt(np.mean((diff-diff.mean((0,1)))**2)))
                require(rms+1.e-6>=np.sqrt(max(sq[u,w],0)),"invalid block bound")
                matches.append(dict(a=tokens[a],b=tokens[b],dy=dy,dx=dx,centered=rms))
        stats.append(dict(n=len(ids),pairs=len(ids)*(len(ids)-1)//2,shifts=48,candidates=count))
        print("shifted",len(ids),count,flush=True)
    dump(PRIVATE/"shifted.json",matches)
    table("shifted.csv",stats)
    return dict(pairs=sum(v["pairs"] for v in stats),shifts=48,candidates=len(matches),
                strong=sum(x["centered"]<=1.5 for x in matches))


def main():
    require(parents()[0]==POOL,"source")
    PRIVATE.mkdir(mode=0o700)
    rows=include()
    key=secrets.token_bytes(32)
    def token(scope,value):
        return hmac.digest(key,(scope+"|"+value).encode(),"sha256").hex()[:32]
    codes=[token("request",r["id"]) for r in rows]
    # Reuse Q6's four-category hardware-free block screen. Its 'fit' bin holds reservoir donors only.
    audit=screen([dict(r,role="fit") if r["role"]=="reservoir" else r for r in rows],codes)
    require(audit["full_1_5"]==0,"aligned near duplicates")
    shifted=translation(rows,codes)
    require(shifted["strong"]==0,"translated near duplicates")
    labels={};paths={};panel=[]
    groups={"extra":"ref","trainfit":"train","reservoir":"donors","dev":"dev"}
    for p in PRODUCTS:
        pack={"batch":token("batch",p)}
        for role,slot in groups.items():
            where=[j for j,r in enumerate(rows) if r["role"]==role and r["product"]==p]
            if slot in ("train","ref","donors"):
                where.sort(key=lambda j:rows[j]["p0_rank"])
                start={"ref":1,"train":9,"donors":25}[slot]
                require([rows[j]["p0_rank"] for j in where]==list(range(start,start+len(where))),"order")
            else:
                where.sort(key=lambda j:token("query-order",codes[j]))
            pack[slot]=[codes[j] for j in where]
            for j in where:
                r=rows[j]
                id0=codes[j]
                paths[id0]=dict(id=id0,path=r["path"],width=1024,height=1024,file_sha256=r["file_sha256"],
                    rgb_sha256=r["rgb_sha256"],rgb_schema=r.get("rgb_schema","size_and_rgb"))
                labels[id0]=dict(batch=pack["batch"],original=r["id"],product=p,group=r["group"],slot=slot,
                    label=int(r["label"]),tiny=bool(r["tiny"]),mask_path=r.get("mask_path"),
                    mask_sha256=r.get("mask_sha256"),area=int(r["mask_pixels"]))
        panel.append(pack)
    panel.sort(key=lambda b:token("batch-order",b["batch"]))
    check_panel(panel)
    dump(PRIVATE/"shuffle.json",dict(key=key.hex()))
    dump(PRIVATE/"routes.json",paths)
    dump(PRIVATE/"labels.json",labels)
    receipt=dump(OUT/"panel.json",panel)
    save("summary.json",dict(pool=POOL,locks=PIN,source=POOL_SHA,scope="E001 six development products only",
        audit=audit,shifted=shifted,key_commit=digest(key),panel=receipt,
        screen="The screen.csv fit bin is surrogate reservoir only. No historical fit used as threshold.",
        order="Setup uses immutable rank; no ids to inference model. Queries by random keyed order.",
        limitations="Finite same-product shifted RGB screen for central crop. No guarantee against rescaled/renamed duplicates."))


if __name__=="__main__":
    main()

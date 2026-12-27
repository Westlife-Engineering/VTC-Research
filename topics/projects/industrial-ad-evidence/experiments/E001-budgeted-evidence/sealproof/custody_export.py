"""D65a. Developer-only source selection and delivery plan for a trusted custodian."""
from collections import Counter
from pathlib import Path
import csv,hmac,json,secrets
from blind.export import PRIVATE,screen
from blind.guard import PIN,PRODUCTS,COUNTS,selected,require,dump,digest,parent
from common import ROOT,OUT,expired,save
from roles.data import load_rgb
from scorecard import parents,table
from sealproof.custody import SIZES,N,validate_rgb
from sealstage.rules import FIT,POOL,POOL_SHA,binary
from sealstage.export import translation


def sources():
    dev=[r for name in PIN for r in selected(name,(ROOT/"roles"/(name+".jsonl")).read_bytes())]
    bases=[r for r in dev if r["role"]=="fit"]
    rows=[r for r in dev if r["role"]!="fit"]
    require(len(bases)==96 and len(rows)==650,"historical fit and development size")
    raw=binary(parent(POOL,"DINO29a"),"pool.jsonl").read_bytes()
    require(digest(raw)==POOL_SHA,"training reservoir lock")
    pool={p:[] for p in PRODUCTS}
    for text in raw.splitlines():
        r=json.loads(text)
        p=r["product"]
        require(p in PRODUCTS and r["role"]=="reservoir" and r["camera"]=="C1","donor scope")
        require(r["official_pool"]==r["e003"]=="train" and not r["label"] and not r["mask_pixels"],"donor origin")
        require(r["cohort"]==("initial" if p in PRODUCTS[:2] else "expand"),"donor product")
        pool[p].append(r)
    for p,n,m in zip(PRODUCTS,SIZES,COUNTS,strict=True):
        require([r["p0_rank"] for r in pool[p]]==list(range(25,81)),"reservoir order")
        rows.extend(pool[p][:n])
        require(sum(r["product"]==p and r["role"]=="dev" for r in rows)==m,"dev counts")
    require(len(rows)==N,"eligible count")
    for k in ("id","group","file_sha256","path"):
        require(len({r[k] for r in rows})==N,"duplicate "+k)
    return rows,bases


def head_audit(rows,bases):
    fit=json.loads(binary(parent(FIT,"DINO26b4-fit"),"summary.json").read_bytes())
    require(set(fit["index"])==set(PRODUCTS),"head scope")
    report=[]
    for p in PRODUCTS:
        job=fit["index"][p]
        chain=parent(job,"DINO26b1-"+p)
        z=json.loads(binary(chain,"summary.json").read_bytes())
        order=sorted((r for r in bases if r["product"]==p),key=lambda r:digest(("Y1/24071/"+r["id"]).encode()))
        require(z["product"]==p and len(order)==16 and z["bases"]==[r["id"] for r in order],"head source")
        require(z["inputs"]==[r["rgb_sha256"] for r in order],"head RGB")
        with binary(chain,"metadata.csv").open() as f:
            edits=Counter(r["id"] for r in csv.DictReader(f))
        require(edits==Counter({u:60 for u in z["bases"]}),"edit count")
        ids=lambda role:[r["id"] for r in sorted((r for r in rows if r["product"]==p and r["role"]==role),
                                                  key=lambda r:r["p0_rank"])]
        require(z["refs"]==ids("extra") and z["ids"][:16]==ids("trainfit"),"head support/fit reuse")
        hit={role:len(set(z["bases"])&{r["id"] for r in rows if r["role"]==role})
             for role in ("extra","trainfit","reservoir","dev")}
        report.append(dict(product=p,bases=len(order),edits=sum(edits.values()),reference_reused=len(z["refs"]),
                           trainfit_reused=len(z["ids"][:16]),**hit))
    table("heads.csv",report)
    return fit["index"]


def main():
    require(parents()[:2]==[POOL,FIT],"locked parents")
    PRIVATE.mkdir(mode=0o700)
    rows,bases=sources()
    jobs=head_audit(rows,bases)
    secret=secrets.token_bytes(32)
    def token(scope,value):
        return hmac.digest(secret,(scope+"|"+value).encode(),"sha256").hex()[:32]
    codes=[token("request",r["id"]) for r in rows]
    audit=screen([dict(r,role="fit") if r["role"]=="reservoir" else r for r in rows],codes)
    require(audit["full_1_5"]==0,"aligned duplicates")
    shifted=translation(rows,codes)
    require(shifted["strong"]==0,"shifted duplicates")
    rgb={}
    for j,r in enumerate(rows):
        expired()
        rgb[codes[j]]=digest(load_rgb(r).tobytes())
    overlap={}
    for field in ("id","group","file_sha256","path","decoded"):
        a=set(rgb.values()) if field=="decoded" else {r[field] for r in rows}
        b={digest(load_rgb(r).tobytes()) for r in bases} if field=="decoded" else {r[field] for r in bases}
        require(len(b)==96,"repeated training base")
        overlap[field]=len(a&b)
    require(not any(overlap.values()),"training base overlap; stop and disclose")
    routes={};labels={};panel=[]
    for p,n in zip(PRODUCTS,SIZES,strict=True):
        b={"batch":token("batch",p)}
        for role,slot,first,count in (("extra","ref",1,8),("trainfit","train",9,16),
                                      ("reservoir","donors",25,n),("dev","dev",None,COUNTS[PRODUCTS.index(p)])):
            ids=[j for j,r in enumerate(rows) if r["product"]==p and r["role"]==role]
            require(len(ids)==count,"role count")
            if first:
                ids.sort(key=lambda j:rows[j]["p0_rank"])
                require([rows[j]["p0_rank"] for j in ids]==list(range(first,first+count)),"rank sequence")
            else:
                ids.sort(key=lambda j:token("query-order",codes[j]))
            b[slot]=[codes[j] for j in ids]
            for j in ids:
                r=rows[j];u=codes[j]
                routes[u]=dict(id=u,path=r["path"],width=1024,height=1024,file_sha256=r["file_sha256"],
                    rgb_sha256=r["rgb_sha256"],rgb_schema=r.get("rgb_schema","size_and_rgb"))
                labels[u]=dict(batch=b["batch"],original=r["id"],product=p,group=r["group"],slot=slot,
                    label=int(r["label"]),tiny=bool(r["tiny"]),mask_path=r.get("mask_path"),
                    mask_sha256=r.get("mask_sha256"),area=int(r["mask_pixels"]))
        panel.append(b)
    panel.sort(key=lambda b:token("batch-order",b["batch"]))
    validate_rgb(panel,rgb)
    dump(PRIVATE/"shuffle.json",dict(key=secret.hex()))
    dump(PRIVATE/"routes.json",routes)
    dump(PRIVATE/"labels.json",labels)
    rh=dump(PRIVATE/"rgb.json",rgb)
    receipt=dump(OUT/"panel.json",panel)
    save("summary.json",dict(pool=POOL,locks=PIN,source=POOL_SHA,scope="E001 development-only rehearsal",
        audit=audit,shifted=shifted,key_commit=digest(secret),panel=receipt,rgb=rh,head=FIT,
        extraction=jobs,overlap=overlap,count=len(rows),donors=SIZES,
        screen="fit bin stands for surrogate donors; exact identity/RGB only for additional historic bases",
        limitations="Trusted same-account workflow. Near-duplicate screen limited to a fixed finite family."))

if __name__=="__main__":
    main()

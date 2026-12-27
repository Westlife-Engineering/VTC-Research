"""Trusted development-only custodian. Never export filenames to the predictor."""
import hmac
import secrets
from collections import Counter
from itertools import combinations_with_replacement
import numpy as np
from common import ROOT,OUT,expired,save
from roles.data import load_rgb
from scorecard import table
from blind.guard import PRODUCTS,COUNTS,PHASES,SIZES,PIN,digest,dump,require,selected

LIMIT,LOOSE = 1.5,3.
PRIVATE = OUT/"private"


def pooled(a):
    return a.reshape(32,32,32,32,3).mean(axis=(1,3))


def distance(feature):
    x = feature.reshape(len(feature),-1)
    y = np.einsum("ij,ij->i",x,x)
    sq = (y[:,None]+y[None,:]-2*(x@x.T))/x.shape[1]
    return np.sqrt(np.maximum(sq,0))


def verify_pair(left,right):
    d = np.asarray(load_rgb(left),dtype=float)-np.asarray(load_rgb(right),dtype=float)
    mse = np.mean(d*d)
    ave = d.mean((0,1))
    return np.sqrt(mse),np.sqrt(max(0.,mse-np.mean(ave*ave)))


def screen(rows,tokens):
    exact = set()
    fields = []
    for r in rows:
        expired()
        im = load_rgb(r)
        h = digest(im.tobytes())
        require(h not in exact,"duplicate decoded RGB")
        exact.add(h)
        fields.append(pooled(np.asarray(im)))
    z = np.stack(fields)
    a = distance(z)
    b = distance(z-z.mean((1,2),keepdims=True))
    near = np.minimum(a,b)
    i,j = np.triu_indices(len(z),1)
    same = np.equal.outer([r["product"] for r in rows],[r["product"] for r in rows])[i,j]
    candidate = near[i,j]<=LIMIT+1.e-7
    require(candidate.sum()<=2048,"excessive candidate workload")
    matches = []
    actual = np.zeros(len(i),bool)
    for n in np.flatnonzero(candidate):
        expired()
        u,v = i[n],j[n]
        raw,norm = verify_pair(rows[u],rows[v])
        require(raw+1e-7>=a[u,v] and norm+1e-7>=b[u,v],"invalid lower bound")
        actual[n] = min(raw,norm)<=LIMIT
        matches.append(dict(left=tokens[u],right=tokens[v],raw=raw,centered=norm,strong=bool(actual[n])))
    kinds = np.array([PHASES.index(r["role"]) for r in rows])
    index = np.minimum(kinds[i],kinds[j])*4+np.maximum(kinds[i],kinds[j])
    summary = []
    for left,right in combinations_with_replacement(range(4),2):
        for key,cond in (("within",same),("across",~same)):
            use = (index==4*left+right)&cond
            x = near[i[use],j[use]]
            summary.append(dict(first=PHASES[left],second=PHASES[right],scope=key,pairs=int(use.sum()),
                 coarse_3=int((x<=LOOSE).sum()),coarse_1_5=int(candidate[use].sum()),
                 full_1_5=int(actual[use].sum()),min_block=float(x.min())))
    require(sum(r["pairs"] for r in summary)==len(i),"pair coverage")
    table("screen.csv",summary)
    dump(PRIVATE/"near.json",matches)
    return dict(images=len(z),pairs=len(i),distinct_rgb=len(exact),coarse_3=int((near[i,j]<=LOOSE).sum()),
                verified=len(matches),full_1_5=int(actual.sum()))


def main():
    PRIVATE.mkdir(mode=0o700)
    rows = [r for origin in PIN for r in selected(origin,(ROOT/"roles"/(origin+".jsonl")).read_bytes())]
    require(len(rows)==746,"approved panel length")
    for k in ("group","id","path","file_sha256"):
        require(len({r[k] for r in rows})==len(rows),"duplicate "+k)
    counts = Counter((r["product"],r["role"]) for r in rows)
    for p,n in zip(PRODUCTS,COUNTS,strict=True):
        require([counts[p,r] for r in PHASES]==[*SIZES,n],"role cardinality")
    key = secrets.token_bytes(32)
    def token(scope,value):
        return hmac.digest(key,(scope+"|"+value).encode(),"sha256").hex()[:32]
    codes = [token("request",r["id"]) for r in rows]
    audit = screen(rows,codes)
    panel,labels,routes = [],{},{}
    for p in PRODUCTS:
        batch = token("batch",p)
        items = []
        for role in PHASES:
            where = [j for j,r in enumerate(rows) if r["role"]==role and r["product"]==p]
            for i in sorted(where,key=lambda j:token("order",codes[j])):
                r = rows[i]
                ticket = codes[i]
                items.append(ticket)
                routes[ticket] = dict(id=ticket,width=1024,height=1024,path=r["path"],
                    file_sha256=r["file_sha256"],rgb_sha256=r["rgb_sha256"],
                    rgb_schema=r.get("rgb_schema","size_and_rgb"))
                labels[ticket] = dict(batch=batch,original=r["id"],product=p,role=role,
                    label=int(r["label"]),tiny=bool(r["tiny"]),group=r["group"],source=r["official_pool"])
        panel.append(dict(batch=batch,items=items))
    panel.sort(key=lambda b:token("batch-order",b["batch"]))
    from blind.guard import check_panel
    check_panel(panel)
    dump(PRIVATE/"shuffle.json",dict(secret=key.hex()))
    dump(PRIVATE/"labels.json",labels)
    dump(PRIVATE/"routes.json",routes)
    p = dump(OUT/"panel.json",panel)
    save("summary.json",dict(audit=audit,locks=PIN,panel=p,scope="Q6 development-only custodian",
              key_commit=digest(key),language="Roles limited at source. Scores and raw images absent from export.",
              roles=list(PHASES),near_rule="min(raw RGB RMS, centered RGB RMS) <= 1.5. Loose block lower bound <= 3."))


if __name__=="__main__":
    main()

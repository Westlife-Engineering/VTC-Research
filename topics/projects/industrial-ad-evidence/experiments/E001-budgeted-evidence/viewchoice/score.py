"""NM01. Two objects x two image orders x two option orders. Each object pair is one unit."""
import sys
from collections import Counter

import numpy as np

from common import expired,parent_file,read_jsonl,save
from scorecard import parents,read,table,dump_metrics,metric
from viewchoice.read import METHODS,ORDERS,panel


LENGTH = {"full":196,"mean":49,"split":98,"copy":98}
FIRST = np.array([1-2*i for i,j in ORDERS])
LETTER = np.array([1-2*(i^j) for i,j in ORDERS])
TRUTH = np.array([1,-1])[:,None]


def unpack(y,i,j,tok):
    assert len(y["scores"])==5 and np.isfinite(y["scores"]).all()
    u = "AB"[i^j]
    before = y["raw"].strip()
    raw = before.removesuffix(".")
    ans = (1 if raw==u else -1) if raw in ("A","B") and y["stop"]=="eos" else 0
    if ans:
        assert tok["AB".index(raw)] in y["tokens"]
    a,b = y["scores"][:2]
    return (a-b)*(1-2*(i^j)),ans,ans if before==raw else 0


def extract(run,p,pos,tokens):
    expired()
    h = read(run)
    assert h["panel"]==p and h["inputs"][0]==p and h["cap"]==8
    assert h["methods"]=={k:list(v) for k,v in METHODS.items()} and h["orders"]==list(map(list,ORDERS))
    assert tokens.setdefault("letters",h["tokens"])==h["tokens"]
    rows = panel(p,h["part"])
    assert len(rows)==h["n"]
    original = read_jsonl(parent_file(run,"choices.jsonl"))
    audit = []
    result = []
    for ix,(o,d) in enumerate(zip(original,rows,strict=True)):
        assert o["uid"]==d["uid"] and len(o["cases"])==2
        signals = {arm:[] for arm in METHODS}
        for j,(case,items) in enumerate(zip(o["cases"],d["views"],strict=True)):
            assert case["templates"]==pos.setdefault("templates",case["templates"])
            assert len(set(case["templates"]))==2 and case["templates"][:2]==case["templates"][2:]
            assert len(case["tests"])==(16 if ix==0 and j==0 else 0)
            audit.extend(case["tests"])
            assert len(items)==len(case["info"])==2
            for k,(z,r) in enumerate(zip(case["info"],items,strict=True)):
                assert r["id"]==z["id"] and r["label"]==int(j==k)
                hashes = z["hashes"]
                assert {key:v["n"] for key,v in hashes.items()}==LENGTH
                assert hashes["copy"]["positions"]==hashes["split"]["positions"]
                assert hashes["copy"]["content"]!=hashes["split"]["content"]
                for key,v in hashes.items():
                    assert v["positions"]==pos.setdefault("layout"+key,v["positions"])
            for arm,parts in METHODS.items():
                r = case["arms"][arm]
                assert r["n"]==sum(LENGTH[s] for s in parts)
                assert r["positions"]==pos.setdefault(arm,r["positions"])
                assert r["positions"]==case["arms"][arm.replace("copy","split")]["positions"]
                signals[arm].append([unpack(y,i,k,h["tokens"]) for y,(i,k) in zip(r["answers"],ORDERS,strict=True)])
        result.append(dict(uid=d["uid"],product=d["product"],part=h["part"],camera=d["camera"],
                           data=signals,repairs=sum(int(bool(z["repair"])) for c in o["cases"] for z in c["info"])))
    native = sum(int(bool(a.get("native"))) for a in audit)
    assert h["calls"]==16*len(rows)+native
    assert max(v["err"] for v in audit)<.2
    return h["model"],result,dict(part=h["part"],n=h["n"],replayed=len(audit),native=native,
                                  err=max(v["err"] for v in audit),top=sum(a["top"] for a in audit),
                                  repairs=sum(r["repairs"] for r in result))


def per_pair(u,a):
    hit = (a*TRUTH==1)
    diff = (u*TRUTH).mean(axis=1)
    return dict(D=diff.mean(axis=1),strict=(diff>0).all(axis=1),hit=hit.sum(axis=(1,2)),
                valid=(a!=0).sum(axis=(1,2)),eight=hit.all(axis=(1,2)),
                four=hit.all(axis=2).sum(axis=1),two_objects=hit.all(axis=1).sum(axis=1),
                c1=u.mean(axis=(1,2)),first=(u*FIRST).mean(axis=(1,2)),letter=(u*LETTER).mean(axis=(1,2)),
                choose_c1=(a==1).sum(axis=(1,2)),choose_first=(a*FIRST==1).sum(axis=(1,2)),
                choose_a=(a*LETTER==1).sum(axis=(1,2)))


def bandwidth(u0,a0,u1,a1):
    # Shift toward camera C1 when it gets additional rows instead of the other camera.
    # Match the total number of LM input rows and average over objects & both orders.
    s = (u0-u1)/2
    good = ((a0[:,0]==1).sum(1)+(a1[:,1]==-1).sum(1))
    bad = ((a1[:,0]==1).sum(1)+(a0[:,1]==-1).sum(1))
    return dict(shift=s.mean(axis=(1,2)),when_c1=s[:,0].mean(1),when_other=s[:,1].mean(1),
                first_gain=(s*FIRST).mean(axis=(1,2)),to_more=((a1==-1)&(a0==1)).sum(axis=(1,2)),
                to_less=((a1==1)&(a0==-1)).sum(axis=(1,2)),oracle=good,opposite=bad,
                positive=(s>0).sum(axis=(1,2)),negative=(s<0).sum(axis=(1,2)))


def aggregate(rows,name,boot):
    n = len(rows)
    arr = {arm:np.asarray([r["data"][arm] for r in rows]) for arm in METHODS}
    assert all(z.shape==(n,2,4,3) for z in arr.values())
    x = {k:(v[...,0],v[...,1]) for k,v in arr.items()}
    measurements = {k:per_pair(*v) for k,v in x.items()}
    b = {k:bandwidth(*x[k+"0"],*x[k+"1"]) for k in ("copy","split")}
    b["split-copy"] = {k:(v-b["copy"][k]) for k,v in b["split"].items()}
    index = np.random.default_rng(271608).integers(n,size=(5000,n)) if boot else None

    def interval(v):
        a = np.asarray(v,dtype=float)
        if index is None:
            return {}
        lo,hi = np.quantile(a[index].mean(1),[.025,.975])
        return dict(lo=lo,hi=hi)

    def pack(vals,means):
        return {k:(float(v.mean()) if k in means else int(v.sum())) for k,v in vals.items()}

    scores = []
    controls = []
    effects = []
    for key,v in measurements.items():
        raw = arr[key][...,2]
        scores.append(dict(group=name,arm=key,n=n,total=8*n,bare=int((raw!=0).sum()),bare_hit=int((raw*TRUTH==1).sum()),
                           **pack(v,("D","c1","first","letter")),**interval(v["D"])))
    for key,v in b.items():
        controls.append(dict(group=name,arm=key,n=n,total=8*n,**pack(v,("shift","when_c1","when_other","first_gain")),
                             **interval(v["shift"])))
    for l,r in (("mean","full"),("mean","copy"),("copy","split"),("split","full"),("copy0","split0"),("copy1","split1")):
        d = measurements[r]["D"]-measurements[l]["D"]
        aa,ab = (x[k][1]*TRUTH==1 for k in (l,r))
        effects.append(dict(group=name,arm=l+"-"+r,n=n,change=float(d.mean()),**interval(d),
                           gain=int((ab&~aa).sum()),loss=int((aa&~ab).sum()),
                           plus=int((d>0).sum()),minus=int((d<0).sum())))
    return scores,controls,effects


def main():
    ids = parents()
    p = ids[0]
    data,checks,pos,tokens = [],[],{},{}
    model = None
    for rid in ids[1:1+int(sys.argv[1])]:
        a,b,c = extract(rid,p,pos,tokens)
        assert model in (None,a)
        model = a
        data.extend(b)
        checks.append(c)
    assert len(data)==len(set(z["uid"] for z in data))
    groups = [("all",data)]
    for key in ("part","product","camera"):
        counts = Counter(r[key] for r in data)
        if len(counts)>1:
            groups.extend((value,[r for r in data if r[key]==value]) for value in sorted(counts))
    outcomes = [aggregate(d,n,n in ("all","pilot","rest")) for n,d in groups]
    for key,values in zip(("read","allocation","moves"),zip(*outcomes,strict=True),strict=True):
        table(key+".csv",[r for rows in values for r in rows])
    table("checks.csv",checks)
    dump_metrics([metric("camera selection "+model,"dev/visibility",v["arm"],"pair_delta",v["D"],
                         "logit","read.csv") for v in outcomes[0][0]])
    save("summary.json",dict(inputs=ids,model=model,n=len(data),checks=checks,panel=p,
                             unit="paired objects",order=ORDERS,interval="pair bootstrap percentile B=5000 seed=271608"))


if __name__=="__main__":
    main()

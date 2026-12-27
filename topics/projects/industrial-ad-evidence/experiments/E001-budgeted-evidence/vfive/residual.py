"""V08. In-sample RGB correction floors on paired, open normal scenes only."""
import csv
from collections import defaultdict

import numpy as np
from PIL import Image
from common import expired, parent_file, save
from crossdata.records import CATS, LOCK, samples
from roles.data import load_rgb
from scorecard import parents, read, table
from vfive.relay import LUT

SIDE = 672
G = 24
N = G*G


def cell(x):
    return x.reshape(G,28,G,28,*x.shape[2:]).mean((1,3)).reshape(N,*x.shape[2:])


def load(r):
    assert r["role"]=="dev" and not r["label"]
    return np.asarray(load_rgb(r).resize((SIDE,SIDE),Image.Resampling.BICUBIC))


def sqmean(x):
    return float(np.mean(x*x))


def lut(x,y):
    k = x.flatten()
    n = np.bincount(k,minlength=256)
    avg = np.bincount(k,weights=y.flatten(),minlength=256)/np.maximum(n,1)
    return avg[x]


def affine(q,r,axis):
    x = q-q.mean(axis,keepdims=True)
    b = r.mean(axis,keepdims=True)
    a = (x*r).mean(axis,keepdims=True)/np.maximum((x*x).mean(axis,keepdims=True),1.e-12)
    return b+a*x


def high_weights(m,amount=.1):
    # Fractional membership at ties. Exactly amount of all elements.
    x = m.ravel()
    n = amount*len(x)
    k = np.partition(x,-int(np.ceil(n)))[-int(np.ceil(n))]
    a = m>k
    b = m==k
    return a+b*((n-a.sum())/b.sum())


def floor(src,dst,j):
    q = src.astype(float)
    r = dst.astype(float)
    err = sqmean(r-q)
    assert err>0.
    gain = float((q*r).mean()/sqmean(q))
    fitted = np.stack([lut(src[:,:,i],r[:,:,i]) for i in range(3)],axis=2)
    e = r-fitted
    res = sqmean(e)
    assert res>0.
    def frac(p):
        return sqmean(r-p)/err
    per = dict(rmse=err**.5,code=j/16,gain=gain,actual=frac(np.asarray(LUT[-j])[src]),
               gain_left=frac(gain*q),affine=frac(affine(q,r,None)),
               per_affine=frac(affine(q,r,(0,1))),shared_lut=frac(lut(src,r)),
               rgb_lut=res/err,res_rmse=res**.5)
    assert per["rgb_lut"]<=min(per["per_affine"],per["shared_lut"],per["actual"])+1.e-9
    assert per["shared_lut"]<=per["affine"]+1.e-9 and per["affine"]<=per["gain_left"]+1.e-9
    v = (e*e).mean(2)
    yr = r.mean(2)
    yq = q.mean(2)
    a,b = np.gradient(yr)
    edge = np.hypot(a,b)
    regions = dict(edge=high_weights(edge),bright=high_weights(np.maximum(yr,yq)),
             dark=high_weights(-np.minimum(yr,yq)),
             high_cross=(yr>=245)!=(yq>=245),low_cross=(yr<=10)!=(yq<=10))
    common = e.mean(2)
    per.update(shared=sqmean(common)/res,slow=sqmean(cell(e))/res,
               slow_shared=sqmean(cell(common))/res,top_energy=float((high_weights(cell(v))*cell(v)).mean()/res))
    for key,weight in regions.items():
        per[key+"_part"] = float((weight*v).mean()/res)
        per[key+"_mass"] = float(weight.mean())
    # Alignment control on a common cropped domain. Hold the look-up table fixed.
    rr = r[2:-2,2:-2]
    costs = {(i,k):sqmean(rr-fitted[2+i:SIDE-2+i,2+k:SIDE-2+k])
             for i in range(-2,3) for k in range(-2,3)}
    best = min(costs.values())
    per["align_fraction"] = float(1-best/costs[0,0]) if costs[0,0] else 0.
    per["align_change"] = int(best<costs[0,0])
    return per,cell(v),cell(edge),cell(np.maximum(yr,yq))


def peaks(d):
    return np.argsort(-d,kind="stable")[:2]


def analyze(source):
    m = read(source)
    p = m["product"]
    assert m["manifest"]==LOCK and p in CATS
    _,rows = samples(p)
    assert m["ids"]==[r["id"] for r in rows]
    codes = list(csv.DictReader(parent_file(source,"inputs.csv").open()))
    assert [r["id"] for r in rows]==[r["id"] for r in codes]
    # Use only the preexisting V05 fit cutoff and dev-normal distances.
    from_run = m["source"]
    old = read(from_run)
    assert old["ids"]==m["ids"]
    file = np.load(parent_file(from_run,"672.npy"),allow_pickle=False,mmap_mode="r")
    d = lambda i:file[i,old["support"].index("global")].max(-1).astype(float)
    pairs = defaultdict(dict)
    for i,r in enumerate(rows):
        if r["role"]=="dev" and not r["label"]:
            pairs[r["group"]][r["source_lighting"]] = i
    cut = max(d(i)[peaks(d(i))].mean() for i in range(16))
    measures,maps,where = {},{},{}
    lights = sorted(set(next(iter(pairs.values())))-{"regular"})
    for group,ix in pairs.items():
        assert sorted(set(ix)-{"regular"})==lights
        first = ix["regular"]
        orig = load(rows[first])
        d0 = d(first)
        where[group,"regular"] = peaks(d0)
        for light in lights:
            expired()
            i = ix[light]
            v = d(i)
            up = peaks(v-d0)
            ids = peaks(v)
            z = v[ids].mean()
            z0 = d0[peaks(d0)].mean()
            per,*dist = floor(load(rows[i]),orig,int(codes[i]["code"]))
            maps[group,light] = dist
            where[group,light] = ids
            measures[group,light] = dict(product=p,group=group,light=light,
                 kind="shift" if light.startswith("shift") else "exposure",new=ids.tolist(),
                 move=up.tolist(),fp=int(z>cut),regular_fp=int(z0>cut),delta=float(z-z0),
                 absdelta=float(abs(z-z0)),cut=float(cut),**per)
    for (group,light),r in measures.items():
        measures_now = dict(new=r.pop("new"),move=r.pop("move"),orig=where[group,"regular"],
                            alien=np.hstack([where[g,light] for g in pairs if g!=group]),
                            other=np.hstack([where[group,l] for l in lights if l!=light]))
        for key,values in zip(("res","edge","bright"),maps[group,light],strict=True):
            weights = high_weights(values)
            for mode,loc in measures_now.items():
                x = values[np.asarray(loc)]
                rank = ((values<x[:,None])+.5*(values==x[:,None])).mean()
                r[key+"_"+mode] = float(rank)
                r[key+"_"+mode+"_hit"] = float(weights[loc].mean())
    return list(measures.values())


def avg(items,keys):
    pools = defaultdict(list)
    for r in items:
        pools[tuple(r[k] for k in keys)].append(r)
    out = []
    for group,rr in pools.items():
        item = dict(zip(keys,group,strict=True))
        item["count"] = len(rr)
        for k,v in rr[0].items():
            if k not in item and type(v) in (float,int):
                item[k] = float(np.mean([r[k] for r in rr]))
        out.append(item)
    return out


def main():
    source = parents()[0]
    ids = read(source)["sources"]
    assert parents()[1:5]==ids
    data = sum((analyze(ref) for ref in ids),[])
    assert len(data)==140 and len({r["group"] for r in data})==27
    table("details.csv",data)
    lights = avg(data,["product","light"])
    table("lights.csv",lights)
    by_scene = avg(data,["product","group"])
    by_type = avg(data,["product","group","kind"])
    for r in by_scene:
        r["kind"] = "all"
    stats = by_scene+by_type
    table("products.csv",avg(stats,["product","kind"]))
    overview = []
    for omit in ("none",*CATS):
        z = [r for r in stats if r["product"]!=omit]
        overview += [dict(omit=omit,weight="scene",**r) for r in avg(z,["kind"])]
        overview += [dict(omit=omit,weight="product",**r) for r in avg(avg(z,["product","kind"]),["kind"])]
    table("overview.csv",overview)
    # Event groups have unequal repeated observations and are descriptive only.
    table("events.csv",avg(data,["fp"]))
    save("summary.json",dict(source=source,runs=ids,manifest=LOCK,regular=len(by_scene),
         changed=len(data),groups=len(lights),false_positive_frames=sum(r["fp"] for r in data),
         scope="Same-scene in-sample RGB residual lower bound. No corrected model output."))


if __name__=="__main__":
    main()

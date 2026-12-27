"""DINO29c. Equal-size reference blocks, nested banks and low-resolution routing.

Selection observes only the 280 view, or support-only data for static arms.
Matched shuffle controls reassign reference choices within product and phase.
"""
import numpy as np
from common import OUT,expired,parent_file,save,read_jsonl
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups,mask_pixels
from frontier.quality import measure,median,aggregate
from mapfusion.area import covered
from mapfusion.subpixel import SUB
from peakspace.peaks import select
from scorecard import read,parents,table,metric,dump_metrics
from subpatch.fixed import BUDGET
from reservoir.distances import extension

SHUFFLES=(0,1,2,3)


def shuffled(counts,seed):
    rng=np.random.default_rng(29000+seed)
    parts=[]
    start=0
    for n in counts:
        order=rng.permutation(n)
        shift=1+int(rng.integers(n-1))
        v=np.roll(order,shift)[order.argsort()]
        assert not np.any(v==np.arange(n)) and len(np.unique(v))==n
        parts.append(v+start)
        start+=n
    return np.concatenate(parts)


def greedy(d,cost):
    """Choose supports minimizing mean residual, or average of the top 5% per item."""
    assert d.shape[1]==64
    picks=[]
    # d[i,j,l] is observation i, candidate reference j, site l.
    covered=np.full((len(d),1,d.shape[2]),np.inf,dtype=d.dtype)
    for _ in range(8):
        r=np.minimum(d,covered)
        if cost=="tail":
            m=max(1,r.shape[-1]//20)
            r=np.partition(r,-m,axis=2)[:,:,-m:]
        value=r.mean((0,2),dtype=float)
        value[picks]=np.inf
        j=int(value.argmin())
        picks.append(j)
        np.minimum(covered,d[:,j:j+1],out=covered)
    return picks


def route(cube,appearance,grid,parts):
    q=sum(parts)
    assert cube.shape==(q+64,64,400)
    repeat=lambda v:np.broadcast_to(v,(q,len(v)))
    for n in (8,16,32,64):
        for i in range(64//n):
            yield "block"+str(n)+"."+str(i),"block",repeat(np.arange(i*n,(i+1)*n))
    # Only the reference-to-reference slice is visible to these choices.
    for cost in ("avg","tail"):
        yield "static."+cost,"static",repeat(greedy(cube[:64],cost))
    # Leave the current image out of any support summary.
    x=appearance
    span=(1-x[:64]@x[:64].T).clip(0.)
    picked=[int(span.mean(1).argmin())]
    while len(picked)<8:
        val=span[:,picked].min(1)
        val[picked]=-1.
        picked.append(int(val.argmax()))
    yield "static.span","static",repeat(picked)
    d=cube[64:]
    grid=grid.reshape(q+64,-1)
    proxy={"global":1-x[64:]@x[:64].T,
           "grid":1-grid[64:]@grid[:64].T/16,
           "mean":d.mean(2,dtype=float),
           "median":np.median(d,axis=2),
           "q90":np.partition(d,359,axis=2)[:,:,359]}
    rank={k:np.argsort(v,axis=1,kind="stable")[:,:8] for k,v in proxy.items()}
    # Coverage-aware routing. Full cheap search is paid even on ultimately small banks.
    owned=d.argmin(axis=1)
    count=np.stack([np.bincount(v,minlength=64) for v in owned])
    rank["win"]=np.argsort(-count,axis=1,kind="stable")[:,:8]
    for strategy,ids in rank.items():
        yield strategy,"embed" if strategy in ("global","grid") else "low64",ids
        for seed in SHUFFLES:
            yield strategy+".perm"+str(seed),"permuted",ids[shuffled(parts,seed)]
        if strategy in ("global","grid","mean"):
            yield strategy+".opposite","opposite",np.argsort(-proxy[strategy],axis=1,kind="stable")[:,:8]


def field(cube,ids):
    """Avoid materializing a copy of all 64 selected high resolution maps."""
    out=np.full((len(ids),cube.shape[2]),np.inf,dtype=cube.dtype)
    i=np.arange(len(ids))
    assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
    for j in ids.T:
        np.minimum(out,cube[i,j],out=out)
    return out


def panel(job,p):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    cfg=read(job,p+".json")
    assert cfg["ids"]==ids and cfg["refs"]==[r["id"] for r in refs+extension(cfg["pool"],p)]
    cube=np.load(parent_file(job,p+".npy"),mmap_mode="r",allow_pickle=False)
    assert list(cube.shape)==cfg["shape"] and cube.dtype==np.float32
    return rows,h,g,cfg,cube


def analyze(job,low,fixed,p):
    rows,h,g,cfg,cube=panel(job,p)
    side=cfg["side"]
    ids=cfg["ids"]
    n=side//14
    if low==job:
        source=cube
    else:
        a,b,c,l,source=panel(low,p)
        assert l["ids"]==ids and l["refs"]==cfg["refs"]
    assert read(fixed,p+".json")["ids"]==ids
    with np.load(parent_file(low,p+".embed.npz")) as e:
        choices=list(route(source,e["appearance"],e["grid"],(16,len(rows)-16,len(h))))
    with np.load(parent_file(fixed,p+".npz")) as f:
        old={k:f[k] for k in f.files if k.startswith(str(side)) or k in ("tiny","sizes")}
    tiny,sizes=old["tiny"],old["sizes"]
    masks=[]
    for i in tiny:
        y,x=mask_pixels(rows[i]["mask_path"],rows[i]["mask_sha256"])
        masks.append(1024*y+x)
    rule="far32" if side>=588 else "g2"
    data={};stats=[];cache={}
    for name,typ,subset in choices:
        expired()
        d=field(cube[64:],subset)
        assert np.isfinite(d).all()
        peak=select(d,n,rule)
        s=standard(peak.score)
        z=(d.astype(float)-peak.score[:16].mean())/peak.score[:16].std()
        loc=median(z,peak.positions,n)
        counts=[]
        for j,pos in enumerate(loc[tiny]):
            key=j,*pos
            if key not in cache:
                cache[key]=covered(pos,n*SUB,masks[j],BUDGET)
            counts.append(cache[key])
        area=np.stack(counts)
        if name=="block8.0":
            tag=str(side)+"b12"+("f" if rule=="far32" else "")
            np.testing.assert_array_equal(s,old[tag+".score"])
            np.testing.assert_array_equal(area,old[tag+".median.area"])
            np.testing.assert_array_equal(loc,old[tag+".median.ix"])
        data[name+".score"]=s
        data[name+".raw"]=peak.score
        data[name+".ix"]=peak.positions
        data[name+".center"]=loc
        data[name+".area"]=area
        data[name+".sel"]=subset.astype(np.uint8)
        u=measure(s,g,rows,tiny,sizes,area)
        ref=data["block8.0.score"]
        tag=s>max(s[:16])
        base=ref>max(ref[:16])
        u.update(gains=(tag[tiny]&~base[tiny]).sum(),loss=(~tag[tiny]&base[tiny]).sum(),
                 fp_up=(tag[g["neg"]]&~base[g["neg"]]).sum(),fp_down=(~tag[g["neg"]]&base[g["neg"]]).sum())
        stats.append(dict(arm=name,family=typ,product=p,side=side,rule=rule,depth=12,shots=subset.shape[1],**u))
    np.savez_compressed(OUT/(p+".npz"),**data)
    save(p+".json",dict(ids=ids,refs=cfg["refs"],product=p,side=side,keys=[k for k,_,_ in choices]))
    print(p,side,len(stats),flush=True)
    return stats


def main():
    job,second=parents()[:2]
    side=read(job)["side"]
    low,fixed=(job,second) if side==280 else (second,parents()[2])
    assert read(low)["side"]==280
    by=[r for p in P for r in analyze(job,low,fixed,p)]
    keys=list(dict.fromkeys(r["arm"] for r in by))
    stats=aggregate(by,keys)
    table("by.csv",by)
    table("macro.csv",stats)
    table("focus.csv",[r for r in stats if r["family"] not in ("opposite","permuted")])
    compare=[]
    for name in keys:
        if not any(k.startswith(name+".perm") for k in keys):
            continue
        actual=next(r for r in stats if r["arm"]==name)
        nul=[r for r in stats if r["arm"].startswith(name+".perm")]
        assert len(nul)==len(SHUFFLES)
        row=dict(arm=name,side=side)
        for m in ("m14","micro","fp","joint2048","half2048","m14_cover2048"):
            v=np.array([r[m] for r in nul])
            row.update({m:actual[m],m+"_null":v.mean(),m+"_lo":v.min(),m+"_hi":v.max()})
        compare.append(row)
    table("compare.csv",compare)
    dump_metrics([metric("DINO29c","six-dev",r["arm"],"m14",r["m14"],"ratio","macro.csv")
                  for r in stats if r["family"]!="permuted"])
    save("summary.json",dict(job=job,low=low,fixed=fixed,side=side,keys=keys,shuffles=SHUFFLES,
          scope="16 trainfit for scale and threshold for each arm. Single-observation alarm. Low routing is always 280.",
          costs="Block/static use no extra query. Embed needs 280 features. Low64 needs a full 280 search. No timing claims."))


if __name__=="__main__":
    main()

"""DINO40a1. Integrate a simple random sample before or after selecting DINO patches."""
from itertools import combinations
from math import comb
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.policy import standard
from evidence.verify import mask_pixels
from frontier.quality import measure,median
from mapfusion.subpixel import SUB
from mapfusion.area import covered
from peakspace.peaks import select
from reservoir.screen import panel
from scorecard import parents,table,read
from smalltower.pairs import summarize
from subpatch.fixed import BUDGET

SIDES=(280,392,588,784)
BLOCKS={"64":(0,64),"32a":(0,32),"32b":(32,64)}

def weights(n,m):
    # Ties break by original position; tied order statistics contribute the same distance.
    assert n>=m>=1
    counts=[comb(n-i-1,m-1) for i in range(n)]
    assert sum(counts)==comb(n,m)
    return np.array([x/comb(n,m) for x in counts])

def expected(order,m):
    w=weights(order.shape[1],m)
    return np.einsum("qij,i->qj",order,w,optimize=False)

def brute(x):
    assert x.shape[1]<=8
    ordered=x.copy()
    ordered.sort(axis=1)
    err=[]
    for m in range(1,len(x[0])+1):
        v=np.mean([x[:,g,:].min(1) for g in combinations(range(x.shape[1]),m)],axis=0,dtype=float)
        d=expected(ordered,m)
        np.testing.assert_allclose(d,v,atol=1.e-14,rtol=1.e-14)
        err.append(float(abs(d-v).max()))
    return max(err)

def aggregate(by,keys):
    groups={}
    for r in by:
        groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    result=[]
    for index,rows in groups.items():
        assert [r["product"] for r in rows]==list(P)
        a=dict(zip(keys,index))
        for k in rows[0]:
            if k in (*keys,"product","cut"): continue
            z=np.array([r[k] for r in rows])
            mean=k.startswith(("m14","roc","auc","capture","macro","delta","mean_","sd_"))
            a[k]=z.mean() if mean else z.sum()
            if k in ("delta_m14","delta_roc","delta_cover","delta_fixed","delta_last","delta_win"):
                a[k+"_loo"]=(z.sum()-z.max())/5
                a[k+"_better"]=(z>1e-12).sum()
        result.append(a)
    return result

def single(side,job,p):
    cfg=read(job)
    rows,h,g,meta,cube=panel(cfg["job"],p)
    assert meta["side"]==side and meta["ids"]==read(job,p+".json")["ids"]
    rule="g2" if side<588 else "far32"
    n=side//14
    tiny=g["pos"][g["tiny"][g["pos"]]]
    neg=g["neg"]
    masks=[]
    for i in tiny:
        y,x=mask_pixels(rows[i]["mask_path"],rows[i]["mask_sha256"])
        masks.append(y*1024+x)
    sizes=np.array(list(map(len,masks)))
    raw=cube[64:]
    out=dict(ids=meta["ids"],tiny=tiny,sizes=sizes,refs=meta["refs"])
    brute_err=brute(raw[:3,:8,:16])
    cache={}
    def area(z,ix):
        loc=median(z,ix,n)
        hits=[]
        for j,pt in enumerate(loc[tiny]):
            c=j,*pt
            if c not in cache:
                cache[c]=covered(pt,n*SUB,masks[j],BUDGET)
            hits.append(cache[c])
        return loc,np.stack(hits)
    stats=[]
    with np.load(parent_file(job,p+".npz")) as prior:
        # Original 8 and full D29c blocks, untouched per-query raw outputs.
        block_scores={}
        for m in (8,16,32,64):
            for j in range(64//m):
                expired()
                root=f"block{m}.{j}."
                fields=raw[:,j*m:(j+1)*m].min(1)
                peak=select(fields,n,rule)
                np.testing.assert_array_equal(peak.score,prior[root+"raw"])
                np.testing.assert_array_equal(peak.positions,prior[root+"ix"])
                block_scores[m,j]=peak.score
                out[root+"raw"]=peak.score
                if (m,j) in ((8,0),(32,0),(32,1),(64,0)):
                    shift=(fields.astype(float)-peak.score[:16].mean())/peak.score[:16].std()
                    loc,v=area(shift,peak.positions)
                    np.testing.assert_array_equal(prior[root+"area"],v)
                    np.testing.assert_array_equal(prior[root+"center"],loc)
        for name,(a,b) in BLOCKS.items():
            size=b-a
            order=np.sort(raw[:,a:b],axis=1)
            np.testing.assert_array_equal(order[:,0],expected(order,size))
            def add(arm,field=None,before=None,base=None):
                expired()
                key=name+"."+arm
                if field is not None:
                    peak=select(field,n,rule)
                    r=peak.score
                    z=(field.astype(float)-r[:16].mean())/r[:16].std()
                    loc,own=area(z,peak.positions)
                    out[key+".ix"]=peak.positions
                    out[key+".center"]=loc
                else:
                    r=before
                    own=out[name+"."+base+".area"]
                score=standard(r)
                out[key+".raw"]=r
                out[key+".score"]=score
                out[key+".area"]=own
                if arm=="min":
                    prefix=f"block{size}.{a//size}."
                    np.testing.assert_array_equal(prior[prefix+"score"],score)
                    np.testing.assert_array_equal(prior[prefix+"area"],own)
                fixed=out[name+".min.area"]
                fixed64=out["64.min.area"]
                u=measure(score,g,rows,tiny,sizes,own)
                f,alert,_,w=summarize(score,g,rows)
                base_score=out[name+".min.score"]
                v,ref,_,q=summarize(base_score,g,rows)
                s=own[:,1]/sizes
                c=fixed[:,1]/sizes
                original=fixed64[:,1]/sizes
                ups=alert[tiny]&~ref[tiny]
                drops=~alert[tiny]&ref[tiny]
                u.update(fixed_half=(alert[tiny]&(c>=.5)).sum(),
                    fixed64_half=(alert[tiny]&(original>=.5)).sum(),
                    m14_fixed=(w*c).mean(),m14_fixed64=(w*original).mean(),
                    m14_fixed_half=(w*(c>=.5)).mean(),
                    macro_geo=s.mean(),macro_win=f["win"]/len(h),
                    delta_m14=f["m14"]-v["m14"],delta_roc=f["roc05"]-v["roc05"],
                    delta_cover=(w*s-q*c).mean(),delta_fixed=((w-q)*c).mean(),
                    delta_win=(f["win"]-v["win"])/len(h),gains=ups.sum(),losses=drops.sum(),
                    fp_up=(alert[neg]&~ref[neg]).sum(),fp_down=(~alert[neg]&ref[neg]).sum(),
                    mean_train=r[:16].mean(),sd_train=r[:16].std())
                stats.append(dict(side=side,bank=name,arm=arm,product=p,**u))
            add("min",order[:,0]);add("second",order[:,1]);add("top2",order[:,:2].mean(1,dtype=float))
            for m in (1,8,16,32):
                if m>=size:continue
                add(f"exp{m}",expected(order,m))
            for m in (8,16,32):
                if m>=size:continue
                subset=raw[:,a:b].reshape(len(raw),size//m,m,n*n).min(2)
                ave=subset.mean(1,dtype=float)
                add(f"map{m}",ave)
                scores=np.stack([block_scores[m,j] for j in range(a//m,b//m)],axis=1)
                add(f"post{m}",before=scores.mean(1),base=f"map{m}")
                add(f"zpost{m}",before=standard(scores).mean(1),base=f"map{m}")
            del order
    np.savez_compressed(OUT/f"{p}.{side}.npz",**out)
    print(side,p,len(stats),flush=True)
    return stats,brute_err

def worker(job):
    side=read(job)["side"]
    data=[single(side,job,p) for p in P]
    return [r for rows,_ in data for r in rows],max(d for _,d in data)

def main():
    jobs=parents()[:4]
    assert [read(j)["side"] for j in jobs]==list(SIDES)
    err=brute(np.random.default_rng(40).integers(0,8,size=(4,8,12)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        data=list(pool.map(worker,jobs))
    by=[r for rows,_ in data for r in rows]
    stats=aggregate(by,("side","bank","arm"))
    table("single.csv",stats);table("by.csv",by)
    table("weights.csv",[dict(n=n,m=m,j=j+1,weight=v) for n in (32,64)
                      for m in (1,8,16,32) for j,v in enumerate(weights(n,m))])
    save("summary.json",dict(parents=jobs,blocks=BLOCKS,products=P,sides=SIDES,arms=len(stats),
        brute=max(err,*[d for _,d in data]),checks="all 8/16/32/64 original block scores+peaks, 8x0 and both 32 and 64 median areas",
        scope="before normalization. zpost averages T16 z scores then standardizes. post uses locations on mean map."))
if __name__=="__main__":
    main()

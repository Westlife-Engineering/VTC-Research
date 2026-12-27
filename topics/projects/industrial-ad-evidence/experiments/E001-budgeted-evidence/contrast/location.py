"""H05. Does the position of a large activation avoid this defect?

Use the same count per target for all rank-shift controls. The leave-one-out
comparison needs no parameter fitting. Keep empty maps and all positives.
"""
import numpy as np
from common import expired, save
from contrast.score import P, DEPTHS, load, outliers
from evidence.verify import mask_cells
from scorecard import parents, read, table, metric, dump_metrics


def raster(z,grid):
    assert z.ndim==2 and z.shape[-1]==4*grid**2
    return z.reshape(-1,grid,grid,2,2).transpose(0,1,3,2,4).reshape(-1,4*grid**2)


def expected_hit(n,t,k):
    """Uniform k distinct from n, t target cells. Exact without replacement."""
    if not k:
        return 0.
    if k>n-t:
        return 1.
    return 1.-np.prod(1.-t/(n-np.arange(k,dtype=float)))


def compare(count,values,pos,neg,nfit):
    assert values.shape[1]==count.shape[1] and len(pos)==len(count)
    high,_=outliers(values)
    rank=(-values).argsort(axis=1,kind="stable").argsort(axis=1)
    result=[]
    for j,i in enumerate(pos):
        k=int(high[i].sum())
        assert np.array_equal(rank[i]<k,high[i])
        target=np.flatnonzero(count[j])
        loc=count[j,target]/count[j].sum()
        same=high[i,target]
        rec=dict(high=k,own=int(same.any()),own_cover=loc@same,occupied=len(target),
                 rand=expected_hit(values.shape[1],len(target),k),rand_cover=k/values.shape[1])
        for tag,index in (("other",pos[pos!=i]),("normal",neg),("train",np.arange(nfit))):
            alt=rank[index][:,target]<k
            rec[tag]=alt.any(-1).mean()
            rec[tag+"_cover"]=(alt@loc).mean()
            raw=high[index][:,target]
            rec[tag+"_raw"]=raw.any(-1).mean()
            rec[tag+"_raw_cover"]=(raw@loc).mean()
        result.append(rec)
    return result


def aggregate(data,labels):
    d=dict(**labels,n=len(data),mean_high=np.mean([r["high"] for r in data]),
           any_high=sum(r["high"]>0 for r in data))
    for key in data[0]:
        if key in labels or key in ("tiny","product","index","occupied","high"):
            continue
        values=[r[key] for r in data]
        d[key]=np.mean(values) if key.endswith("_cover") else sum(values)
    return d


def main():
    source=read(parents()[0])["index"]
    details=[];product=[];macro=[]
    targets=(16,17,18,20,23,24,28,32)
    for size in ("3B","7B"):
        for side in (392,672):
            grouped={key:[] for key in targets}
            for p in P:
                expired()
                a,b,c,rows,h,g,_,norm=load(source[p][str(side)][size])
                assert (a,b,c)==(p,side,size)
                i=g["pos"]
                count=mask_cells([rows[j] for j in i],side//14)
                for depth in targets:
                    v=raster(norm[:,DEPTHS.index(depth)],side//28)
                    data=compare(count,v,i,g["neg"],g["nfit"])
                    for j,z in enumerate(data):
                        z.update(product=p,index=int(i[j]),tiny=int(g["tiny"][i[j]]))
                        details.append(dict(size=size,side=side,depth=depth,**z))
                    grouped[depth].extend(data)
                    product.append(aggregate(data,dict(size=size,side=side,depth=depth,product=p)))
            for depth,data in grouped.items():
                assert len(data)==275 and sum(v["tiny"] for v in data)==213
                for key,subset in [("all",data),("tiny",[r for r in data if r["tiny"]])]:
                    d=aggregate(subset,dict(size=size,side=side,depth=depth,scope=key))
                    if key=="all":
                        print(size,side,depth,*(round(d[k],3) for k in "mean_high own other normal train rand".split()))
                        if size=="3B" and side==392 and depth==18:
                            assert d["own"]==5
                    macro.append(d)
    table("detail.csv",details)
    table("product.csv",product)
    table("macro.csv",macro)
    dump_metrics([metric("H05","positive-dev",f"{r['size']}.{r['side']}.b{r['depth']}",
                         "own_minus_other",r["own"]-r["other"],"count","macro.csv")
                  for r in macro if r["scope"]=="all" and r["depth"] in (18,23,32)])
    save("summary.json",dict(n=275,tiny=213,scope="Development positives only. No action selection.",
                             counts="hit and expected hit counts, coverage is a mean fraction of defect pixels",
                             directions="Other positive, development normal, trainfit. Rank matched to target k. Raw also retained.",
                             baseline="threshold 10x lower median. Ties in donor ranking use raster order.",
                             source=source))


if __name__=="__main__":
    main()

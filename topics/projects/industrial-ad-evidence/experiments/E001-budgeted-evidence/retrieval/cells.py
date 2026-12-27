"""P22. Exact top-two mean via per-cell upper and lower bounds.

Simulate reference access on P20 distances. A witness set of at least
two cells gives the second-order statistic a lower bound. Any unqueried
subpatch below it cannot increase the top two. Tied cells may differ.
"""
from itertools import product
import numpy as np
from common import expired,save
from retrieval.score import load,MODELS,P
from decision.sequence import ARMS,reference
from retrieval.prefix import KEYS
from scorecard import parents,read,table,metric,dump_metrics
from vision.analyze import reduce

M=(2,8,16,32)
R=(1,2,4)
ORDERS=("first","fit")
DEPTHS=(8,12,16,20,23)
TILES=np.arange(196).reshape(2,7,2,7).transpose(0,2,1,3).reshape(4,49)


def plan(ub,take,oracle,order):
    """Only read the oracle at the selected locations."""
    n=len(ub)
    leads=order[:,:take]
    first=np.zeros((n,196,4),bool)
    first[np.arange(n)[:,None],leads]=True
    known=np.full_like(ub,-np.inf)
    known[first]=oracle[first]
    assert np.all(known[first]<=ub[first])
    lower=np.partition(known.max(-1),-2,axis=1)[:,-2]
    assert np.all(np.isfinite(lower))
    remain=(ub>lower[:,None,None])&~first
    known[remain]=oracle[remain]
    assert np.all(known[remain]<=ub[remain])
    # Perfectly packed cell and subpatch costs vs reusing each 7x7 tile.
    def cost(mask):
        calls=mask.any((1,2))
        cells=mask.any(2)
        tile=cells[:,TILES].sum(2)
        return np.stack([calls,mask.sum((1,2))/4,cells.sum(1),tile.max(1)*4,(tile>0).sum(1)*49])
    return reduce(known.max(-1),2),cost(first)+cost(remain),lower


def main():
    p20,u22,p21=parents()[:3]
    index=read(p20)["index"]
    assert read(p21)["source"]==p20 and read(p21)["u22"]==u22
    parts=[];stages=[];checks=0
    for p,m in product(P,MODELS):
        expired()
        name,tower,rows,h,g,a,cfg=load(index[m][p])
        assert (name,tower)==(p,m)
        logs=read(u22,p+".json")
        prior=read(p21,p+".json")
        assert [r["id"] for r in rows+h]==logs["ids"]
        assert prior["ids"]==logs["ids"][16:len(rows)]
        n=len(rows)-16
        stages_pred=logs["plans"][m]
        depth={arm:np.array(stages_pred[arm]["depth"])[16:n+16] for arm in KEYS}
        reads={arm:np.array(stages_pred[arm]["reads"])[16:n+16] for arm in KEYS}
        neg=g["neg"]-16
        cost={};z={};denom=196*8
        detail={}
        for j in DEPTHS:
            expired()
            data=np.asarray(a[:n+16,j-1])
            full=data.min(-1)
            expected=reduce(full.max(-1),2)
            z[j]=(expected-expected[:16].mean())/expected[:16].std()
            logs_fit=prior["detail"][m]["greedy"][str(j)]
            detail[j]={}
            for order,r in product(ORDERS,R):
                subset=(list(range(8)) if order=="first" else logs_fit)[:r]
                ub=data[16:,:,:,subset].min(-1)
                ranked=np.argsort(-ub.max(-1),axis=1,kind="stable")
                for take in M:
                    key=f"{order}.r{r}.k{take}"
                    pred,c,lower=plan(ub,take,full[16:],ranked)
                    assert np.array_equal(pred,expected[16:])
                    checks+=n
                    c[0]+=1
                    c[1:]=(r*196+(8-r)*c[1:])/denom
                    assert np.all(c[1:3]<=1) and np.all(c[2:]>=c[1:-1]-1.e-10)
                    cost.setdefault(key,{})[j]=c
                    detail[j][key]=dict(c=c.tolist(),lower=lower.tolist())
                    stages.append(dict(product=p,model=m,depth=j,order=order,r=r,take=take,
                        items=n,passes=c[0].sum(),patch=c[1].sum(),cells=c[2].sum(),pad=c[3].sum(),
                        tiles=c[4].sum(),two_pass=np.sum(c[0]==2)))
        save(f"{p}.{m}.json",dict(ids=prior["ids"],by_depth=detail,scores={j:x.tolist() for j,x in z.items()}))
        for arm in KEYS:
            pair,guards=ARMS[arm]
            at=[k for k,_ in guards]+[pair[1]]
            assert np.array_equal(sum(depth[arm]>=j for j in at),reads[arm])
            assert reference(z,pair,guards).tolist()==stages_pred[arm]["scores"][:n+16]
            for order,r,take in product(ORDERS,R,M):
                key=f"{order}.r{r}.k{take}"
                c=sum(cost[key][j]*(depth[arm]>=j) for j in at)
                parts.append(dict(product=p,model=m,arm=arm,order=order,r=r,take=take,
                        items=n,reads=reads[arm].sum(),neg_reads=reads[arm][neg].sum(),
                        passes=c[0].sum(),patch=c[1].sum(),cells=c[2].sum(),pad=c[3].sum(),
                        tiles=c[4].sum(),neg_cells=c[2,neg].sum()))
    total=[];metrics=[]
    for m,arm,order,r,take in product(MODELS,KEYS,ORDERS,R,M):
        d=dict(model=m,arm=arm,order=order,r=r,take=take)
        s=[row for row in parts if all(row[k]==v for k,v in d.items())]
        assert [row["product"] for row in s]==list(P)
        d.update({k:sum(row[k] for row in s) for k in s[0] if k not in d and k!="product"})
        for k in ("passes","patch","cells","pad","tiles"):
            d[k+"_fraction"]=d[k]/d["reads"]
        d["normal_fraction"]=d["neg_cells"]/d["neg_reads"]
        d["batch_increment"]=(d["passes"]-d["reads"])/d["items"]
        total.append(d)
        if order=="fit":
            metrics.append(metric("P22","six-dev",f"{m}.{arm}.{order}.{r}.{take}","cell_fraction",d["cells_fraction"],"fraction","macro.csv"))
            if m=="7B" and arm=="tri12":
                print(r,take,*(round(d[k+"_fraction"],3) for k in ("passes","patch","cells","pad","tiles")))
    assert checks==506*2*len(DEPTHS)*len(R)*len(M)*len(ORDERS)
    table("product.csv",parts)
    table("macro.csv",total)
    table("stage.csv",stages)
    dump_metrics(metrics)
    save("summary.json",dict(source=p20,u22=u22,p21=p21,n=506,checks=checks,
          patch="Ideal per-subpatch demand relative to eight references per queried layer.",
          cells="Same for all four subpatches of each requested cell.",
          pad="Padded to maximum active positions among four 7x7 tiles per round and sample.",
          tiles="Always compute all positions in each touched 7x7 tile. All ratios omit selector and synchronization.",
          verification="Exact top-two mean and induced guarded scores. Does not claim full heatmap, location or time equality."))


if __name__=="__main__":
    main()

"""X04e. Cross one removed donor and one omitted dev control, holding K/V sources fixed."""
import itertools
import csv
import numpy as np
from cacheorigin.subsets import read_input,prob,SUPPORTS
from common import expired,parent_file,save
from scorecard import parents,read,table
from contrast.score import P
from vision.analyze import reduce


def decompose(before,after,tiny,neg,idx):
    lookup=prob(len(neg))
    def value(mask):
        v=after if mask&1 else before
        z=(after if mask&4 else before)[neg].copy()
        z[neg==idx]=(after if mask&2 else before)[idx]
        return lookup[(v[tiny,None]>z).sum(1)].mean()
    val=[value(i) for i in range(8)]
    resp=np.zeros(3)
    for order in itertools.permutations(range(3)):
        mask=0
        for b in order:
            new=mask|(1<<b)
            resp[b]+=(val[new]-val[mask])/6
            mask=new
    assert abs(sum(resp)-(val[-1]-val[0]))<1.e-12
    return dict(delta=val[-1]-val[0],tiny=resp[0],one=resp[1],other=resp[2])


def main():
    src=parents()[0]
    index=read(src)["index"]
    control={(r["product"],r["support"],int(r["bits"]),r["arm"]):r
             for r in csv.DictReader(parent_file(src,"all.csv").open())}
    allrows=[];audit=[];shift=[];stats=[]
    for p in P:
        expired()
        rows,h,g,x,keep=read_input(index[p],p)
        neg=g["neg"]
        tiny=g["pos"][g["tiny"][g["pos"]]]
        loo=prob(len(neg)-1)
        for j,support in enumerate(SUPPORTS):
            y={}
            for donor in range(9):
                ids=np.array([i for i in range(8) if i+1!=donor])
                b=255 if not donor else 255-(1<<(donor-1))
                z=x[ids,:,j].min(0).max(-1)
                scores=reduce(z,2)
                y[donor]=scores
                gap=0
                for a,mode in enumerate(("U","M")):
                    v=scores[a]
                    beats=v[tiny,None]>v[neg]
                    rec=control[p,support,b,mode]
                    assert abs(float(rec["m14"])-prob(len(neg))[beats.sum(1)].mean())<1.e-12
                    gap=gap+(1 if not a else -1)*loo[beats.sum(1)[:,None]-beats].mean(0)
                    if p=="bottle_cap" and donor in (0,2):
                        idx=46
                        assert idx in neg
                        peaks=np.argsort(-z[a,idx],kind="stable")[:2]
                        raw=x[ids,a,j,idx]
                        nearest=raw.min(0)
                        patches=nearest[peaks].argmax(-1)
                        winners=ids[raw[:,peaks,patches].argmin(0)]+1
                        fit=v[:16]
                        audit.append(dict(support=support,removed=donor,mode=mode,score=v[idx],
                            high_normal=v[neg].max(),normal_idx=neg[v[neg].argmax()],tiny_above=(v[tiny]>v[idx]).sum(),
                            cut=fit.max(),fit_idx=fit.argmax(),micro=(v[tiny]>fit.max()).sum(),fp=(v[neg]>fit.max()).sum(),
                            first=np.flatnonzero(keep[idx])[peaks[0]],second=np.flatnonzero(keep[idx])[peaks[1]],
                            first_nearest=winners[0],second_nearest=winners[1],rank=float(rec["m14"])))
                if donor==0:
                    ref=gap
                else:
                    for n,idx in enumerate(neg):
                        allrows.append(dict(product=p,support=support,slot=donor,dev_index=idx,
                            add_full=ref.mean()-gap.mean(),add_after_drop=ref[n]-gap[n],
                            coupled=ref.mean()-gap.mean()-ref[n]+gap[n]))
            if p=="bottle_cap":
                for a,mode in enumerate(("U","M")):
                    src0=y[2][a];target=y[0][a]
                    d=decompose(src0,target,tiny,neg,46)
                    lo,hi=src0[:16].max(),target[:16].max()
                    change=((target[tiny]>hi).sum()-(src0[tiny]>lo).sum())
                    via_score=(change+(target[tiny]>lo).sum()-(src0[tiny]>hi).sum())/2
                    shift.append(dict(support=support,mode=mode,**d,micro=change,
                                      via_query=via_score,via_cut=change-via_score))
            q=[r for r in allrows if r["product"]==p and r["support"]==support]
            hit=max(q,key=lambda r:abs(r["coupled"]))
            stats.append(hit)
            print(p,support,hit["slot"],hit["dev_index"],hit["coupled"])
    table("coupled.csv",allrows)
    table("peaks.csv",stats)
    table("bottle.csv",audit)
    table("channel.csv",shift)
    save("summary.json",dict(parent=src,pairs=len(allrows),n_products=len(P),depth=23,
         width=384,diagnostic="Post hoc, last-minus-omitted donor marginal on U-M rank gap. No threshold reset for negative deletion."))


if __name__=="__main__":
    main()

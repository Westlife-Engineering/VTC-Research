"""I09. Paired contrast and sensitivity to the identity of the maximum training negative."""
import csv
from itertools import product
import numpy as np
from common import expired,save,parent_file
from contrast.score import P
from evidence.verify import mask_cells
from firstblocks.run import DEPTHS
from firstblocks.fill import ORIGINAL
from firstblocks.factorial import corners,ORDERS,SEGMENTS
from firstblocks.score import summary,load,levels,by_group,differences,pool,comparisons
from scorecard import parents,read,table,dump_metrics,metric
from vision.analyze import reduce

ARMS=tuple(map("".join,product("37",repeat=3)))


def alerts(z,g):
    tiny=g["pos"][g["tiny"][g["pos"]]]
    above=z[tiny,None]>z[g["neg"]]
    cs=z[:16]
    cut=np.array([cs.max(),*[np.delete(cs,j).max() for j in range(16)]])
    return dict(tiny=z[tiny,None]>cut,fp=z[g["neg"],None]>cut,rank=above.sum(1),above=above,maxid=cs.argmax())


def transitions(pair,x,y):
    a,b=x["tiny"][:,0],y["tiny"][:,0]
    change=y["rank"]-x["rank"]
    r=dict(pair=pair,same_peak=int(x["maxid"]==y["maxid"]),peak_a=x["maxid"],peak_b=y["maxid"])
    for side,mask in [("new",~a&b),("lost",a&~b)]:
        r[side]=int(mask.sum())
        r[side+"_same_set"]=int((mask&(x["above"]==y["above"]).all(1)).sum())
        r[side+"_same_rank"]=int((mask&(change==0)).sum())
        r[side+"_better"]=int((mask&(change>0)).sum())
        r[side+"_worse"]=int((mask&(change<0)).sum())
        same=(change==0)|((x["rank"]<14)&(y["rank"]<14))
        r[side+"_same_m14"]=int((mask&same).sum())
    for k in ("tiny","fp"):
        first=x[k].sum(0)
        last=y[k].sum(0)
        v=last-first
        r[k]=v[0]
        r[k+"_del_lo"]=v[1:].min()
        r[k+"_del_hi"]=v[1:].max()
        r[k+"_del_a"]=v[1+x["maxid"]]
        r[k+"_del_b"]=v[1+y["maxid"]]
        r[k+"_extra_a"]=first.max()-first[0]
        r[k+"_extra_b"]=last.max()-last[0]
        assert v[1:].min()<=v[0]<=v[1:].max()
    assert r["tiny"]==r["new"]-r["lost"]
    return r


def endpoints(anchor):
    a,b,c,d=[anchor+key for key in ("33","37","73","77")]
    return comparisons([("attention",[a,c],[b,d]),("mlp",[a,b],[c,d]),("both",[a,d],[a,d])])


def sensitivity(p,d,full):
    for k in ["tiny","fp"]:
        contributions=[]
        for order in ORDERS:
            before=order[:order.index("L")]
            a,b=["".join("7" if s in before+x else "3" for s in SEGMENTS) for x in ["","L"]]
            contributions.append(full[b][k].sum(0)-full[a][k].sum(0))
        v=np.mean(contributions,axis=0)
        yield dict(product=p,depth=d,metric=k,fixed=v[0],min_one=v[1:].min(),max_one=v[1:].max(),
                   mean_one=v[1:].mean(),max3=v[1+full["3333"]["maxid"]],max7=v[1+full["7777"]["maxid"]])


def main():
    i07,*runs=parents()
    idx={p:r for r in runs for p in read(r)["products"]}
    assert set(idx)==set(P) and all(read(r)["i07"]==i07 for r in runs)
    detail=[];parts=[];moves=[];leave=[]
    for p in P:
        expired()
        rows,h,g,maps=load(idx[p],p)
        i06=read(i07)["index"][p]
        a0=load(read(i06)["first"],p)
        a1=load(i06,p)
        assert a0[:2]==a1[:2]==(rows,h)
        counts=mask_cells([rows[i] for i in g["pos"]],14)
        for d,arms in maps.items():
            assert set(arms)==set(ARMS)
            scores={};delete={};vectors={}
            for k,x in arms.items():
                scores[k],delete[k]=summary(p,rows,g,counts,x,d,k)
                detail.append(scores[k])
                vectors[k]=alerts(reduce(x,2),g)
            source={k:a0[3][d][v] for k,v in ORIGINAL.items()}
            source.update(a1[3][d])
            full={k:alerts(reduce(v,2),g) for k,v in source.items()}
            for context,(i,j) in corners("L"):
                moves.append(dict(product=p,depth=d,**transitions(i+"-"+j,full[i],full[j])))
            leave.extend(sensitivity(p,d,full))
            for anchor in "37":
                pathways=endpoints(anchor)
                for item in differences(dict(product=p,depth=d),scores,delete,pathways):
                    item["part"]=anchor+"."+item["part"]
                    parts.append(item)
                for name,(a,b,c,e) in pathways.items():
                    for i,j in dict.fromkeys([(a,b),(c,e)]):
                        moves.append(dict(product=p,depth=d,**transitions(i+"-"+j,vectors[i],vectors[j])))
            moves.append(dict(product=p,depth=d,**transitions("333-777",vectors["333"],vectors["777"])))
    macro=levels(detail)
    shifts=list(pool(parts))
    changes=[]
    for record,q in by_group(moves,["depth","pair"]):
        for k in q[0]:
            if k not in ("product","depth","pair","peak_a","peak_b"):
                record[k]=sum(r[k] for r in q)
        changes.append(record)
    totals=[]
    for rec,q in by_group(leave,["depth","metric"]):
        for k in ["fixed","min_one","max_one","mean_one","max3","max7"]:
            rec[k]=sum(v[k] for v in q)
        totals.append(rec)
    with parent_file(i07,"i07-attribution.csv").open() as f:
        prior={(int(v["depth"]),v["metric"]):float(v["value"]) for v in csv.DictReader(f) if v["segments"]=="L"}
    for t in totals:
        field="micro" if t["metric"]=="tiny" else "fp"
        assert abs(t["fixed"]-prior[t["depth"],field])<1e-10
    base={(v["depth"],v["arm_name"]):v for v in macro}
    for d in DEPTHS:
        for anchor in "37":
            delta=base[d,anchor+"77"]["m14"]-base[d,anchor+"33"]["m14"]
            value=sum(r["average"] for r in shifts if r["depth"]==d and r["metric"]=="m14" and
                      r["part"] in (anchor+".attention",anchor+".mlp"))
            assert abs(value-delta)<1e-10
    table("i09-leave.csv",leave)
    table("i09-deletion.csv",totals)
    table("i09-products.csv",detail)
    table("i09-levels.csv",macro)
    table("i09-parts.csv",parts)
    table("i09-effects.csv",shifts)
    table("i09-transitions.csv",moves)
    table("i09-changes.csv",changes)
    dump_metrics([metric("I09","six-dev",v["part"],"m14_diff",v["average"],"fraction","i09-effects.csv")
                  for v in shifts if v["metric"]=="m14" and v["depth"]==20])
    save("summary.json",dict(index=idx,prior=i07,depths=DEPTHS,n=506,auxiliary=172,
        paths={k:endpoints(k) for k in "37"},sensitivity="Drop same one of 16 training controls within pair."))


if __name__=="__main__":
    main()

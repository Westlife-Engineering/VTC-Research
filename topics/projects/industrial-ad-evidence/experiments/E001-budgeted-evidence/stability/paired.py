"""W07. Fixed readouts. Exact paired comparison over identical subsets of development normals."""
from math import comb
import csv
import numpy as np
from common import PRODUCTS,EXPAND,expired,save,parent_file
from contrast.score import load,NAMES
from evidence.verify import mask_cells
from scorecard import parents,read,table
from vision.analyze import reduce

KEYS=("main","same20","same23","depth392","depth672")
P=PRODUCTS+EXPAND


def comparisons(index,p,model):
    summaries={}
    for s in (392,672):
        q,side,size,rows,h,g,maps,_=load(index[p][str(s)][model])
        assert (q,side,size)==(p,s,model)
        if s==392:
            ids=rows
        else:
            assert rows==ids
        pos,neg=g["pos"],g["neg"]
        tiny=g["tiny"][pos]
        assert all(rows[i]["role"]=="dev" for i in np.r_[pos,neg])
        counts=mask_cells([rows[i] for i in pos],s//28)
        k=2 if s==392 else 6
        for depth in (20,23):
            x=maps[:,NAMES.index(f"b{depth}")]
            z=reduce(x,k)
            cells=np.argsort(-x[pos],axis=1,kind="stable")[:,:k]
            hits=np.take_along_axis(counts,cells,axis=1).sum(1)>0
            exceed=z[pos,None]>z[neg]
            assert len(set(z[neg]))==len(neg)
            summaries[s,depth]=(exceed,hits)
    a,b,c,d=[summaries[key] for key in ((392,20),(392,23),(672,20),(672,23))]
    output=[]
    for name,(old,new) in zip(KEYS,((a,d),(a,c),(b,d),(a,b),(c,d)),strict=True):
        left,l_hit=old
        right,r_hit=new
        n=left.shape[1]
        for m in (4,8,12,14,16,19,24,32):
            if m>=n:
                continue
            def prob(mask):
                return np.array([comb(int(k),m)/comb(n,m) for k in mask.sum(1)])
            u,v,both=prob(left),prob(right),prob(left&right)
            up,down=v-both,u-both
            assert (up>=0).all() and (down>=0).all()
            assert np.allclose(up-down,v-u)
            row=dict(product=p,model=model,comparison=name,m=m,normal=n,all=len(u),tiny=int(tiny.sum()),
                     fp=n/(m+1),all_low=float(u.sum()),all_high=float(v.sum()))
            for key,value in (("low",u),("high",v),("both",both),("up",up),("down",down),
                              ("up_hit",up*r_hit),("down_hit",down*l_hit),("low_hit",u*l_hit),
                              ("high_hit",v*r_hit),("both_hit",both*r_hit*l_hit)):
                row[key]=float(value[tiny].sum())
            output.append(row)
    return output


def reduce_table(rows):
    out=[]
    for model in ("3B","7B"):
        for key in KEYS:
            for scope,products,ms in (("all",P,(4,8,12,14)),("initial",PRODUCTS,(14,)),
                                      ("expand",EXPAND,(4,8,12,14,16,19,24,32))):
                for m in ms:
                    part=[r for r in rows if r["comparison"]==key and r["model"]==model and r["product"] in products and r["m"]==m]
                    assert len(part)==len(products)
                    for drop in ("none",)+products if key=="main" and scope!="initial" else ("none",):
                        q=[r for r in part if r["product"]!=drop]
                        agg={k:sum(t[k] for t in q) for k in q[0] if k not in ("product","model","comparison","m")}
                        delta=float(np.mean([(r["high"]-r["low"])/r["tiny"] for r in q]))
                        out.append(dict(scope=scope,drop=drop,model=model,comparison=key,m=m,macro_delta=delta,**agg))
    return out


def main():
    src,prev=parents()
    index=read(src)["index"]
    with parent_file(prev,"repeat-product.csv").open() as f:
        expected={(r["tower"],r["product"],int(r["side"])):float(r["micro"]) for r in csv.DictReader(f)
                  if r["threshold"]=="dev"}
    data=[]
    for p in P:
        for model in ("3B","7B"):
            expired()
            q=comparisons(index,p,model)
            row,=[r for r in q if r["comparison"]=="main" and r["m"]==(14 if p in PRODUCTS else 16)]
            for side,key in ((392,"low"),(672,"high")):
                assert abs(row[key]-expected[model,p,side])<1e-10
            data.extend(q)
    agg=reduce_table(data)
    table("paired-product.csv",data)
    table("paired-curve.csv",[r for r in agg if r["drop"]=="none"])
    table("paired-leave.csv",[r for r in agg if r["drop"]!="none"])
    save("summary.json",dict(source=src,checks=24,scope="dev-normal subset diagnostics, fixed source readouts and GT projection after scoring",
         main=[r for r in agg if r["comparison"]=="main" and r["m"] in (14,16,19) and r["drop"]=="none"]))


if __name__=="__main__":
    main()

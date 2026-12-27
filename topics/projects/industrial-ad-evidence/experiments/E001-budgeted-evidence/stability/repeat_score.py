"""W04. Alternative normal fits. Compare scores from a single shared bank per tower."""
import csv
import numpy as np
from common import parent_file,expired,sha,save
from contrast.assets import REVISIONS
from contrast.score import load,NAMES
from scorecard import parents,read,table
from stability.repeat import P,PRODUCTS,SPEC,original
from stability.shift import probability,H02
from vision.analyze import reduce


def trio(run,model,p,side):
    s=read(run)
    assert s["model"]==model and s["revision"]==REVISIONS[model]
    rec=s["maps"][f"{p}-{side}"]
    assert rec["depth"]==SPEC[side] and rec["ids"]==[x["id"] for x in original(p)]
    prev=np.load(parent_file(run,f"{p}-{side}.npy"),allow_pickle=False)
    assert sha(prev.tobytes())==rec["sha"]
    q,r,m,rows,_,g,maps,_=load(rec["source"])
    assert (p,side,model)==(q,r,m)
    current=maps[:len(rows),NAMES.index("b"+str(SPEC[side]))]
    return prev,current,g


def rank(a,b):
    margin=a[:,None]-b
    return float(((margin>0)+.5*(margin==0)).mean())


def study(run,model,p,side):
    prev,current,g=trio(run,model,p,side)
    k=2 if side==392 else 6
    x=reduce(current,k)
    a,b=x[:16],reduce(prev,k)
    if model=="3B":
        name="b20/stop" if side==392 else "b20/only672"
        z=read(H02,p+".json")["scores"][name][:len(x)]
        assert np.allclose((x-a.mean())/a.std(),z,atol=1e-10,rtol=0)
    y,v=x[g["neg"]],x[g["pos"]]
    tiny=x[g["pos"][g["tiny"][g["pos"]]]]
    quota=14 if p in PRODUCTS else 16
    base=dict(product=p,tower=model,side=side,fit_pool="test" if p in PRODUCTS else "train",
              normal=len(y),all=len(v),tiny=len(tiny),m=quota)
    row=dict(**base,dev_over_trainfit=rank(y,a),dev_over_fit=rank(y,b),fit_over_trainfit=rank(b,a),
             dev_over_joined=rank(y,np.r_[a,b]),normal_alerts_agree=int(((y>a.max())&(y>b.max())).sum()),
             micro_alerts_agree=int(((tiny>a.max())&(tiny>b.max())).sum()),micro_auc=rank(tiny,y))
    for field,data in (("trainfit",a),("fit",b),("dev",y)):
        row[field+"_top"]=float(data.max())
        row[field+"_median"]=float(np.median(data))
        row[field+"_sd"]=float(data.std())
    records=[]
    for role,pool in (("trainfit",a),("fit",b),("dev",y)):
        for n in sorted(set((quota,16))) if role!="dev" else (quota,):
            record=dict(base,threshold=role,m=n)
            for label,data in (("fp",y),("tp",v),("micro",tiny)):
                calc=probability(data,pool,n,same=(label=="fp" and role=="dev"))
                record[label]=float(calc.sum())
                record[label+"_rate"]=float(calc.mean())
                if n==16 and role!="dev":
                    assert np.array_equal(calc,data>pool.max())
            records.append(record)
    return row,records


def summaries(rows):
    output=[]
    for cohort,products,m in (("initial",P[:2],14),("expanded",P[2:],16),("six",P,16),
                              ("five",[p for p in P if p!="end_cap"],16)):
        for model in REVISIONS:
            for side in SPEC:
                for role in ("trainfit","fit","dev"):
                    if cohort in ("six","five") and role=="dev":
                        continue
                    part=[r for r in rows if r["product"] in products and r["tower"]==model and
                          r["side"]==side and r["threshold"]==role and r["m"]==m]
                    assert len(part)==len(products)
                    agg=dict(cohort=cohort,tower=model,side=side,threshold=role,m=m)
                    for field in ("normal","all","tiny","fp","tp","micro"):
                        agg[field]=sum(r[field] for r in part)
                    for field in ("fp","tp","micro"):
                        agg[field+"_macro"]=float(np.mean([r[field+"_rate"] for r in part]))
                    output.append(agg)
    return output


def main():
    first,last,src,h03,h02=parents()
    assert h02==H02
    ranks=[]
    queries=[]
    index=read(src)["index"]
    for name,run in (("3B",first),("7B",last)):
        for p in P:
            for side in SPEC:
                expired()
                assert read(run)["maps"][f"{p}-{side}"]["source"]==index[p][str(side)][name]
                q,s=study(run,name,p,side)
                ranks.append(q)
                queries.extend(s)
    tab=summaries(queries)
    with parent_file(h03,"combination.csv").open() as f:
        compare={r["arm"]:r for r in csv.DictReader(f)}
    for r in tab:
        if r["tower"]=="3B" and r["side"]==392 and r["cohort"]=="six":
            historic=compare["20.extra."+r["threshold"]]
            assert all(int(historic[k])==r[k] for k in ("micro","fp","tp"))
    table("repeat-ranks.csv",ranks)
    table("repeat-product.csv",queries)
    table("repeat-summary.csv",tab)
    save("summary.json",dict(arms=tab,revisions=REVISIONS,scope="development-only direct readouts",
                             h03_exact=True,h02_z_tolerance=1e-10,rasters=0))


if __name__=="__main__":
    main()

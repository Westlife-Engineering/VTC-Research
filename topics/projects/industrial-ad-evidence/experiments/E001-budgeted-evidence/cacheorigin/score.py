"""X04b. Average over complementary halves before products, keep paired controls."""
import csv
import numpy as np
from cacheorigin.cross import ARMS4,DEPTHS,splits
from common import expired,save,sha,parent_file
from contrast.score import P
from evidence.verify import groups,mask_cells
from scale.audit import record,effect
from scale.score import alerts
from scorecard import parents,read,table,metric,dump_metrics
from vision.analyze import reduce

PAIRS={"same":("AA","BB"),"cross":("BA","AB"),"masked":("MA","MB"),
       "eight_bg":("UA","UB"),"eight_bank":("AU","BU"),"all":("UU","UU"),"no_bg":("MU","MU")}
DIFFS=(("same","cross"),("cross","masked"),("same","masked"),("eight_bg","masked"),
       ("all","no_bg"),("all","eight_bg"),("all","eight_bank"))
COUNTS="micro fp tp tiny_hit tiny_hit_alert win tie v_alert h_alert".split()
MEANS="auc_all tiny_roc05 m14 m14_hit normal normal_peak tiny cut".split()
FIELDS=MEANS+COUNTS
DIRECTIONS="micro_up micro_down fp_up fp_down joint_up joint_down m14_up m14_down".split()


def verify(job):
    cfg=read(job,"design.json")
    p=cfg["product"]
    rows,h,g,refs=groups(p)
    assert cfg["ids"]==[r["id"] for r in rows+h] and cfg["refs"]==[r["id"] for r in refs]
    assert cfg["arms"]==list(ARMS4) and cfg["depths"]==list(DEPTHS)
    assert cfg["splits"]==splits().astype(int).tolist()
    a=np.load(parent_file(job,"maps.npy"),allow_pickle=False)
    assert a.shape==(len(rows+h),len(splits()),12,len(DEPTHS),196)
    checks=list(csv.DictReader(parent_file(job,"checks.csv").open()))
    for r,x,c in zip(rows+h,a,checks,strict=True):
        assert c["id"]==r["id"] and c["sha"]==sha(x.tobytes())
    assert np.isfinite(a).all() and np.all((a<-1)==(a[:,:1,:1,:1]<-1))
    return p,rows,g,a


def each(job,raw,desc,contrasts):
    p,rows,g,a=verify(job)
    counts=mask_cells([rows[k] for k in g["pos"]],14)
    pos,neg=g["pos"],g["neg"]
    tiny=pos[g["tiny"][pos]]
    for i,mapset in enumerate(a.transpose(1,3,2,0,4)):
        expired()
        for depth,mats in zip(DEPTHS,mapset,strict=True):
            tags=dict(product=p,depth=depth,split=i+1)
            parts={}
            for arm,mat in zip(ARMS4,mats,strict=True):
                d,obs=record(p,392,rows,g,counts,mat,arm,2,depth=depth,split=i+1)
                z=reduce(mat,2)
                assert d["cut"]==np.max(z[:16])
                d.update(normal=np.mean(z[neg]),normal_peak=np.max(z[neg]),tiny=np.mean(z[tiny]))
                parts[arm]=(d,obs)
                raw.append(d)
            cells={}
            for name,arms in PAIRS.items():
                cells[name]={k:np.mean([parts[x][0][k] for x in arms]) for k in FIELDS}
                desc.append(dict(**tags,arm=name,**cells[name]))
            for new,base in DIFFS:
                diff={k:cells[new][k]-cells[base][k] for k in FIELDS}
                pairs=[effect(parts[l],parts[r]) for l,r in zip(PAIRS[base],PAIRS[new],strict=True)]
                diff.update({k:np.mean([d[k] for d in pairs]) for k in DIRECTIONS})
                assert abs(diff["m14"]*len(tiny)-diff["m14_up"]+diff["m14_down"])<1.e-7
                assert abs(diff["micro"]-diff["micro_up"]+diff["micro_down"])<1.e-7
                # Cross the order of replacing normal and positive ranks in m14.
                w=[]
                for l,r in zip(PAIRS[base],PAIRS[new],strict=True):
                    u,v=(reduce(mats[ARMS4.index(b)],2) for b in (l,r))
                    w.append(alerts(v[tiny,None]>u[neg],14).mean()-alerts(u[tiny,None]>v[neg],14).mean())
                diff["via_tiny"]=(diff["m14"]+np.mean(w))/2
                diff["via_neg"]=diff["m14"]-diff["via_tiny"]
                contrasts.append(dict(**tags,arm=new+"-"+base,**diff))


def combine(entries,pairwise):
    keys=FIELDS+(DIRECTIONS+["via_tiny","via_neg"] if pairwise else [])
    macro=[];by_product=[]
    for depth in DEPTHS:
        for arm in dict.fromkeys(row["arm"] for row in entries):
            tags=dict(depth=depth,arm=arm)
            rows=[r for r in entries if r["depth"]==depth and r["arm"]==arm]
            product=[]
            for p in P:
                seq=[r for r in rows if r["product"]==p]
                assert len(seq)==len(splits())
                stat={k:np.mean([r[k] for r in seq]) for k in keys}
                groups=np.array([r["m14"] for r in seq])
                by_product.append(dict(**tags,product=p,**stat,low=groups.min(),high=groups.max()))
                product.append(stat)
            result={k:(np.mean if k in MEANS+["via_tiny","via_neg"] else np.sum)
                    ([row[k] for row in product]) for k in keys}
            y=np.array([[r["m14"] for r in rows if r["product"]==p] for p in P])
            loo=(y.mean(1).sum()-y.mean(1))/(len(P)-1)
            result.update(delete_min=loo.min(),delete_max=loo.max(),positive=int((y.mean(1)>1.e-12).sum()),
                          low=y.min(1).mean(),high=y.max(1).mean())
            # Enumerate independent choices of split by product, never treating them as extra test objects.
            values=np.zeros(1)
            for row in y:
                values=np.add.outer(values,row).ravel()
            assert abs(values.mean()/len(P)-result["m14"])<1.e-10
            result.update(positive_fraction=float(np.mean(values>1.e-12)))
            macro.append(dict(**tags,**result))
    return macro,by_product


def main():
    raw=[];desc=[];contrasts=[]
    index={read(job)["product"]:job for job in parents()[:6]}
    assert set(index)==set(P)
    for p in P:
        each(index[p],raw,desc,contrasts)
    table("observed.csv",raw)
    table("paired.csv",contrasts)
    macro,prod=combine(desc,False)
    diff,dprod=combine(contrasts,True)
    metrics=[]
    for name,items in (("arms",macro),("products",prod),("effects",diff),("by_product",dprod)):
        table(name+".csv",items)
        if name not in ("arms","effects"):
            continue
        for row in items:
            if row["depth"]==23:
                print(name,row["arm"],*(round(row[k],5) for k in "m14 low high micro fp win tiny_hit".split()))
            metrics.append(metric("X04b","six-dev",row["arm"]+".b"+str(row["depth"]),
                                  "m14_delta" if name=="effects" else "m14",row["m14"],
                                  "fraction",name+".csv"))
    dump_metrics(metrics)
    save("summary.json",dict(index=index,n=506,depths=DEPTHS,arms=PAIRS,
        groups=len(splits()),independent_choices=len(splits())**len(P),
        meaning="Each product gets equal split weight then macro. Counts sum across products. Effects left-right.",
        observed=len(raw)))


if __name__=="__main__":
    main()

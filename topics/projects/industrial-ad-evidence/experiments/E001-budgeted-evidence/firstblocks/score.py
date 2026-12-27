"""I05. Two ordered interventions and their pooled segment contrasts."""
from math import comb
import csv
import numpy as np
from common import expired,save,paired,read_jsonl,parent_file,sha
from contrast.score import P
from evidence.verify import mask_cells,groups
from scale.audit import record,macro
from scale.score import alerts
from scorecard import parents,read,table,dump_metrics,metric
from firstblocks.run import ARMS,DEPTHS,SIDE
from vision.analyze import reduce


def load(run,p):
    cfg=read(run)
    rows,h,g,ref=groups(p)
    assert cfg["side"]==SIDE and cfg["depths"]==list(DEPTHS)
    arms=cfg["arms"]
    details=cfg["details"][p]
    assert details["ref"]==[v["id"] for v in ref] and details["n"]==len(rows+h)
    records=read_jsonl(parent_file(run,f"{p}.jsonl"))
    paired(records,rows+h)
    data=np.load(parent_file(run,f"{p}.npy"),allow_pickle=False)
    assert data.shape==(len(records),len(arms),len(DEPTHS),196) and np.isfinite(data).all()
    assert all(r["sha"]==sha(x.tobytes()) for r,x in zip(records,data,strict=True))
    return rows,h,g,{d:{key:data[:,j,i] for j,key in enumerate(arms)} for i,d in enumerate(DEPTHS)}


def summary(p,rows,g,counts,x,d,key):
    a,b=record(
        p,SIDE,rows,g,counts,x,f"{d}.{key}",2,depth=d,arm_name=key)
    beat=b["beats"]
    z=reduce(x,2)
    assert z[:16].max()==a["cut"]
    n=beat.shape[1]
    v=np.array([comb(i,14)/comb(n-1,14) for i in range(n)])
    delete=v[beat.sum(1)[:,None]-beat.astype(int)].mean(0)
    assert abs(delete.mean()-a["m14"])<1e-10
    a.update(m1=beat.mean(),m4=alerts(beat,4).mean(),del_lo=delete.min(),del_hi=delete.max(),
             dev_tail=(z[g["neg"]].max()-z[:16].mean())/z[:16].std(),vis_rate=a["win"]/a["n"])
    return a,delete


def by_group(rows,fields):
    groups_={}
    for r in rows:
        key=tuple(r[k] for k in fields)
        groups_.setdefault(key,[]).append(r)
    for key,q in groups_.items():
        assert {r["product"] for r in q}==set(P) and len(q)==6
        yield dict(zip(fields,key,strict=True)),q


def levels(detail):
    vals=[]
    for rec,q in by_group(detail,["depth","arm_name"]):
        t=macro(q,["depth","arm_name","arm"])
        for k in ("m1","m4","dev_tail","vis_rate"):
            t[k]=np.mean([r[k] for r in q])
        vals.append(t)
    return vals


def comparisons(paths):
    result={}
    for name,left,right in paths:
        assert len(left)==len(right)==2
        result[name]=(*left,*right)
    return result


def differences(group,metrics,delete,paths):
    for name,(a,b,c,e) in paths.items():
        # a->b, c->e are identically oriented from 3B to 7B.
        for k in ("m14","m1","m4","tiny_roc05","m14_hit","tiny_pixel","auc_all","vis_rate","micro","fp","tp","win","tiny_hit","dev_tail"):
            x=metrics[b][k]-metrics[a][k]
            y=metrics[e][k]-metrics[c][k]
            r=dict(**group,part=name,metric=k,first=x,last=y,average=.5*(x+y),gap=y-x)
            if k=="m14":
                arr=.5*(delete[b]-delete[a]+delete[e]-delete[c])
                r.update(delete_lo=arr.min(),delete_hi=arr.max())
            yield r


def pool(parts):
    for rec,q in by_group(parts,["depth","part","metric"]):
        linear=sum if rec["metric"] in ("micro","fp","tp","win","tiny_hit") else np.mean
        for k in ("first","last","average","gap"):
            rec[k]=linear([r[k] for r in q])
        v=np.array([r["average"] for r in q])
        omitted=(v.sum()-v)/(1 if linear==sum else 5)
        rec.update(positive=int((v>1e-10).sum()),negative=int((v< -1e-10).sum()),
                   drop_lo=omitted.min(),drop_hi=omitted.max())
        if rec["metric"]=="m14":
            rec.update(delete_lo=np.mean([r["delete_lo"] for r in q]),delete_hi=np.mean([r["delete_hi"] for r in q]))
        yield rec


def main():
    base,*runs=parents()
    with parent_file(base,"factorial.csv").open() as f:
        prior={int(r["depth"]):r for r in csv.DictReader(f) if r["metric"]=="m14" and r["seam"]=="8" and r["side"]=="392"}
    idx={p:run for run in runs for p in read(run)["products"]}
    assert set(idx)==set(P) and all(read(run)["i03"]==base for run in runs)
    one=["3","7.0","7.4","7.7","7.8","7"]
    two=["7","3.0","3.4","3.7","3.8","3"]  # traverse last-to-first for 3B→7B
    segments=["embed","b1_4","b5_7","b8","b9_end"]
    paths=comparisons([(k,one[j:j+2],two[j:j+2][::-1]) for j,k in enumerate(segments)]
                      +[("b1_7",one[1:4:2],two[1:4:2][::-1]),("through8",one[0:5:4],two[0:5:4][::-1]),("total",one[::5],two[::-5])])
    details=[];parts=[]
    for p in P:
        expired()
        rows,h,g,data=load(idx[p],p)
        counts=mask_cells([rows[i] for i in g["pos"]],14)
        for d,maps in data.items():
            assert list(maps)==list(ARMS)
            stats={};delete={}
            for key,x in maps.items():
                stats[key],delete[key]=summary(p,rows,g,counts,x,d,key)
                details.append(stats[key])
            parts.extend(differences(dict(product=p,depth=d),stats,delete,paths))
    scores=levels(details)
    shifts=list(pool(parts))
    for d in DEPTHS:
        terms={r["part"]:r for r in shifts if r["metric"]=="m14" and r["depth"]==d}
        for name in ["first","last","average"]:
            assert abs(sum(terms[k][name] for k in segments)-terms["total"][name])<1e-12
        if d in (20,23):
            assert abs(terms["through8"]["first"]-float(prior[d]["pref_given3"]))<1e-12
            assert abs(terms["through8"]["last"]-float(prior[d]["pref_given7"]))<1e-12
            assert abs(terms["through8"]["average"]-float(prior[d]["prefix"]))<1e-12
            assert abs(terms["b9_end"]["average"]-float(prior[d]["suffix"]))<1e-12
        for name,r in terms.items():
            print(d,name,*[round(r[k],4) for k in ("first","last","average","gap","drop_lo","drop_hi","delete_lo","delete_hi")])
    table("i05-product.csv",details);table("i05-levels.csv",scores)
    table("i05-parts.csv",parts);table("i05-effects.csv",shifts)
    dump_metrics([metric("I05","six-dev",v["part"],"m14_diff",v["average"],"fraction","i05-effects.csv")
                  for v in shifts if v["metric"]=="m14" and v["depth"]==20])
    save("summary.json",dict(index=idx,base=base,paths=paths,n=506,auxiliary=172,segments=segments,
                             note="first = switch in increasing depth, last = decreasing. gap=last-first."))


if __name__=="__main__":
    main()

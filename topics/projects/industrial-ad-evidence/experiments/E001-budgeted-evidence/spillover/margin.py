"""MC03b. Geometric audit only. Frozen outputs and previously used visible masks."""
import csv
from collections import defaultdict
import numpy as np
from common import parent_file,save,read_jsonl
from evidence.verify import groups,mask_pixels
from bias.exchange import pair_table
from scorecard import parents,read,table,metric,dump_metrics
from spillover.natural_score import METHODS,FIELDS,COUNT,ALL

MEASURES=("single","D_swap","D_balanced","D_pair","D_all","dual","joint","all8","Q_positive",
       "D","N","Q","C","common","distinct","abs_C","D_slot","D_unbound")
IND=[FIELDS.index(k) for k in MEASURES]


def distances(row,cells):
    y,x=mask_pixels(row["mask_path"],row["mask_sha256"])
    assert len(x)==row["mask_pixels"]
    pts=14*(np.stack([y,x],1).astype(np.int64)*2+1)
    result=[]
    for c in cells:
        origin=np.array(divmod(c,14))*2048
        diff=pts-origin
        within=((diff>=0)&(diff<2048)).all(1)
        d=np.maximum(0,np.maximum(-diff,diff-2048)).max(1)
        assert (within==(d==0)).all()
        result.append((within.sum(),d.min()/28))
    return np.asarray(result).T


def inspect(job,meta,x):
    src=read(job)["jobs"]
    out=[]
    cursor=0
    for p,r in zip(ALL,src,strict=True):
        rows,h,g,_=groups(p)
        pairs=pair_table(rows,h,g)
        obs=read_jsonl(parent_file(r,"events.jsonl"))[::2]
        for (kind,u,v),e in zip(pairs,obs,strict=True):
            m=meta[cursor]
            assert (m["product"],int(m["j"]))==(p,e["j"])
            assert e["ids"]==[(rows+h)[i]["id"] for i in (u,v)] and e["primary"]
            assert (m["vis"]=="True")== (kind=="visibility")
            q=e["q"]
            record=dict(product=p,j=e["j"],kind=kind,order=e["order"])
            if kind=="visibility":
                cells=[e["window"][q^k] for k in range(4)]
                count,gap=distances(rows[u],cells)
                total=rows[u]["mask_pixels"]
                assert count[0]/total==float(m["coverage"]) and count.sum()/total==float(m["hotcoverage"])
                record.update(complete=count[0]==total,isolated=count[0]>0 and count[1:].sum()==0,
                 cross=count[0]>0 and count[1:].sum()>0,hit=count[0]>0,miss=count.sum()==0,
                 gap=gap[1:].min(),outermax=gap[1:].max(),allgap=gap.min(),coverage=count[0]/total,
                 **{f"gap{k}":gap[k] for k in range(4)},**{f"px{k}":count[k] for k in range(4)})
            out.append(record)
            cursor+=1
    assert len(out)==len(x)==286
    return out


def subsets(data):
    regions=defaultdict(list)
    combos=defaultdict(list)
    for i,m in enumerate(data):
        if m["kind"]=="normal":
            regions["normal"].append(i)
            continue
        for key in ("complete","isolated","cross","hit","miss"):
            if m[key]:
                regions[key].append(i)
        if m["miss"] and m["allgap"]>12:
            regions["miss_all12"].append(i)
        if not m["hit"]:
            continue
        for radius in (0,6,12):
            slots=[j for j in (1,2,3) if m[f"gap{j}"]>radius]
            if slots:
                combos[f"any{radius}"].append((i,slots))
                if m["complete"]:
                    combos[f"whole_any{radius}"].append((i,slots))
            if 3 in slots:
                combos[f"diagonal{radius}"].append((i,[3]))
            if len(slots)==3:
                regions[f"outer{radius}"].append(i)
                if m["complete"]:
                    regions[f"whole_outer{radius}"].append(i)
    for radius in (0,6,12):
        for key in ("outer","whole_outer"):
            regions.setdefault(f"{key}{radius}",[])
        for key in ("any","whole_any","diagonal"):
            combos.setdefault(f"{key}{radius}",[])
    assert regions["isolated"]==regions["outer0"] and regions["complete"]==regions["whole_outer0"]
    assert len(regions["isolated"])+len(regions["cross"])==len(regions["hit"])==87
    return regions,combos


def main():
    job=parents()[0]
    cfg=read(job)
    assert cfg["arms"]==list(METHODS) and cfg["fields"]==list(FIELDS)
    with parent_file(job,"meta.csv").open() as f:
        meta=list(csv.DictReader(f))
    x=np.load(parent_file(job,"paired.npz"))["x"]
    assert x.shape==(286,len(METHODS),len(FIELDS))
    np.testing.assert_allclose(x[:,[METHODS.index(a) for a in ("across","vertical","opposite")]].mean(1),x[:,-1])
    data=inspect(job,meta,x)
    table("distances.csv",data)
    x=x[:,:,IND]
    regions,combos=subsets(data)
    rng=np.random.default_rng(79031)
    totals=[]
    detail=[]
    zone=[]
    effects=[]
    def process(key,ix,slots=None):
        n=len(ix)
        slots_total=sum(len(s) for s in slots) if slots is not None else None
        zone.append(dict(group=key,n=n,slots=slots_total,products=len({data[i]["product"] for i in ix}),
                         coverage=np.mean([data[i]["coverage"] for i in ix]) if n and key!="normal" else None))
        if not n:
            return
        base=("full","target","opposite","other3","omit","mid","flip","repeat")
        arms={a:x[ix,METHODS.index(a)] for a in base}
        if slots is not None:
            assert list(METHODS[2:5])==["across","vertical","opposite"]
            arms["clear"]=np.stack([x[i,[1+j for j in pos]].mean(0) for i,pos in zip(ix,slots,strict=True)])
        parts=[]
        for p in ALL:
            picks=[i for i,r in enumerate(ix) if data[r]["product"]==p]
            if picks:
                parts.append(rng.choice(picks,size=(4096,len(picks))))
                for a,v in arms.items():
                    detail.append(dict(group=key,product=p,arm=a,n=len(picks),
                                    **dict(zip(MEASURES,v[picks].mean(0)))))
        indices=np.concatenate(parts,1)
        w=np.stack([np.bincount(t,minlength=n) for t in indices])
        for a,v in arms.items():
            out=dict(group=key,arm=a,n=n)
            for field,col in zip(MEASURES,v.T,strict=True):
                out[field]=col.sum() if field in COUNT else col.mean()
            totals.append(out)
            for b in ("zero","target","full"):
                if b==a:
                    continue
                z=v if b=="zero" else v-arms[b]
                lo,hi=np.quantile(w@z/n,[.025,.975],axis=0)
                for k,field in enumerate(MEASURES):
                    if field in ("single","joint","D_balanced","D_all","Q","Q_positive","C","distinct"):
                        effects.append(dict(group=key,arm=a,ref=b,n=n,field=field,rate=z[:,k].mean(),
                                low=lo[k],high=hi[k],plus=np.maximum(z[:,k],0).sum(),minus=np.maximum(-z[:,k],0).sum()))
    for key,ix in regions.items():
        process(key,ix)
    for key,v in combos.items():
        process(key,[i for i,_ in v],[s for _,s in v])
    table("populations.csv",zone)
    table("margins.csv",totals)
    table("margin_ci.csv",effects)
    table("margin_products.csv",detail)
    dump_metrics([metric("MC03b",v["group"],v["arm"],"D_balanced",v["D_balanced"],"pairs","margins.csv")
                 for v in totals if v["arm"] in ("clear","omit")])
    save("summary.json",dict(job=job,items=len(x),regions=len(zone),seed=79031,bootstrap=4096,
          note="Mask support geometry is diagnostic only. Each workpiece pair has equal weight."))


if __name__=="__main__":
    main()

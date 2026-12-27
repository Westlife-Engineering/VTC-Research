"""Shared N development diagnostics. No role changes or pre-localization filtering."""
from collections import defaultdict
import numpy as np
from bias.pair_score import summary
from common import EXPAND, PRODUCTS, expired, save, sha
from evidence.verify import load_map, localization, mask_cells
from scorecard import parents, read, roc_weights, table
from support.score import bootstrap, changes, compare
from vision.analyze import reduce


def donor(rows):
    by=defaultdict(list)
    for i,r in enumerate(rows):
        by[r["role"]].append(i)
    alt=np.arange(len(rows))
    for group in by.values():
        indices=sorted(group,key=lambda i:sha(f"N01/42/{rows[i]['id']}".encode()))
        alt[indices]=np.roll(indices,1)
    assert np.all(alt!=np.arange(len(alt))) and np.unique(alt).size==len(alt)
    return alt


def assess(p,side,name,picks,z,rows,h,g,counts):
    n=len(rows)
    assert z.shape==(n+len(h),) and np.isfinite(z).all()
    d=summary(z[:n],z[n:],**g)
    pos,neg=g["pos"],g["neg"]
    tiny=g["tiny"][pos]
    ids=pos[tiny]
    alert=z>d["cut"]
    w=roc_weights(z,neg)
    cut=np.sort(z[:g["nfit"]])[-2]
    gap=z[g["ix"]]-z[n:]
    wins=(gap>0).astype(float)+.5*(gap==0)
    sample=dict(win=wins,near=wins[g["close"]],fp=alert[neg],micro=alert[ids],tp=alert[pos])
    d.update(product=p,side=side,arm=name,fp_max=int((z[neg]>cut).sum()),
             micro_max=int((z[ids]>cut).sum()),fit_ties=int((z[:g["nfit"]]==d["cut"]).sum()),
             dev_ties=int((z[g["nfit"]:n]==d["cut"]).sum()),unique=int(np.unique(z[g["nfit"]:n]).size),
             lo=float(z[g["nfit"]:n].min()),hi=float(z[g["nfit"]:n].max()),tiny_roc05=float(w[ids].mean()))
    if picks is not None:
        overlap=counts[:,picks[pos]].sum(-1)
        hit=overlap.diagonal()>0
        null=((overlap>0).sum(1)-hit)/(len(hit)-1)
        coverage=overlap.diagonal()/counts.sum(1)
        d.update(tiny_hit=int(hit[tiny].sum()),null=float(null[tiny].sum()),
                 tiny_pixel=float(coverage[tiny].mean()),tiny_alert_hit=int((hit[tiny]&alert[ids]).sum()),
                 tiny_joint05=float((hit[tiny]*w[ids]).mean()))
        sample.update(hit=hit[tiny],both=hit[tiny]&alert[ids])
    return d,sample


def evaluate(builder,source=None,trim=0):
    if source is None:
        source,=parents()
    index=read(source)["index"]
    detailed=[]
    total=[]
    for side in [392,672]:
        effects={}
        for p in PRODUCTS+EXPAND:
            expired()
            prod,size,rows,h,g,names,x=load_map(index[p][str(side)])
            assert prod==p and size==side
            k=round((side//28)**2*.01)
            a,b=[x[:,names.index(f"{i}.raw.eight")].astype(float) for i in (16,20)]
            alt=donor(rows+h)
            scores=builder(a,b,alt,k)
            assert np.array_equal(scores["b20"][1],reduce(b,k))
            if trim:
                assert trim==8 and g["nfit"]==16
                rows=rows[trim:]
                g=dict(g,nfit=16-trim,pos=g["pos"]-trim,neg=g["neg"]-trim,ix=g["ix"]-trim,tiny=g["tiny"][trim:])
                scores={name:(None if ix is None else ix[trim:],z[trim:]) for name,(ix,z) in scores.items()}
                alt=None
            # All scores/locations chosen before the independent mask audit.
            save(f"{p}-{side}.json",dict(ids=[r["id"] for r in rows+h],donor=alt.tolist() if alt is not None else None,k=k,
                  values={name:dict(scores=z.tolist(),ix=None if ix is None else ix.tolist()) for name,(ix,z) in scores.items()}))
            counts=mask_cells([rows[i] for i in g["pos"]],side//28)
            effects[p]={}
            for name,(ix,z) in scores.items():
                d,v=assess(p,side,name,ix,z,rows,h,g,counts)
                detailed.append(d)
                if name=="b20":
                    base=v
                effects[p][name]={field:t.astype(float)-base[field] for field,t in v.items()}
        families=[list(k for k,(ix,z) in scores.items() if (ix is None)==no_loc) for no_loc in (True,False)]
        limits={}
        for keys in families:
            if keys:
                limits.update(bootstrap(effects,keys))
        for key in scores:
            part=[v for v in detailed if v["side"]==side and v["arm"]==key]
            assert len(part)==6
            counts="win tie near_win near_tie tiny_hit tiny_alert_hit tp micro fp micro_max fp_max null fit_ties dev_ties"
            stats={k:sum(d[k] for d in part) for k in counts.split() if k in part[0]}
            for k in "auc_all v_norm h_norm v_h tiny_roc05 tiny_joint05 tiny_pixel".split():
                if k in part[0]:
                    stats[k]=float(np.mean([d[k] for d in part]))
            paired={field:np.concatenate([effects[p][key][field] for p in PRODUCTS+EXPAND])
                    for field in effects[PRODUCTS[0]][key]}
            total.append(dict(side=side,arm=key,**stats,**changes(paired),**limits[key]))
            print(side,key,*[round(stats.get(k,0),4) for k in
                        "win tie near_win tiny_hit micro fp fp_max auc_all h_norm tiny_roc05 tiny_joint05".split()])
    table("products.csv",detailed)
    table("all.csv",total)
    save("summary.json",dict(index=index,total=total,reference="b20",fit_template_per_product=trim,fit_cut_per_product=16-trim,
           population="506 dev, 172 hidden, 96 disjoint trainfit, per product extra8 memory",
           intervals="5000 fixed-product bootstrap, fixed thresholds; exploratory",
           fp_max="one dropped trainfit per product, per-product worst case"))


def select(x,k):
    order=np.argsort(-x,axis=1,kind="stable")[:,:k]
    return order,reduce(x,k)

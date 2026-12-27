"""S01. Paired decomposition of pixel sampling, bank mismatch and lattice scale."""
from math import comb
from itertools import product
import numpy as np

from common import EXPAND,PRODUCTS,expired,paired,read_jsonl,parent_file,save,sha
from contrast.score import load as reference,NAMES,P
from evidence.verify import mask_cells
from scorecard import dump_metrics,metric,parents,read,table
from support.area import score
from vision.analyze import reduce

S=(392,672)
D=(16,20,23)


def load(run):
    cfg=read(run,"design.json")
    p,side,model,rows,h,g,maps,_=reference(cfg["base"])
    assert (cfg["model"],cfg["side"],cfg["product"])==(model,side,p)
    assert cfg["sources"]==list(S) and cfg["taps"]==list(D) and cfg["radii"]==[0,1,2]
    vals=read_jsonl(parent_file(run,"predictions.jsonl"))
    paired(vals,rows+h)
    x=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
    assert x.shape==(len(rows+h),2,2,3,3,(side//28)**2)
    assert np.isfinite(x).all()
    assert all(sha(v.tobytes())==r["sha"] for r,v in zip(vals,x,strict=True))
    i=S.index(side)
    assert np.array_equal(x[:,i,i,:,1],maps[:,[NAMES.index(f"b{k}") for k in D]])
    return model,side,p,rows,h,g,x


def alerts(beats,m):
    """Conditional probability of strict exceedance of max of m sampled controls."""
    n=beats.shape[1]
    # U20 also leaves the normal query itself out. For n=m the only
    # admissible subset is the complete set, including every tied control.
    assert n>=m>0 and beats.dtype==np.bool_
    return np.asarray([comb(int(k),m)/comb(n,m) for k in beats.sum(1)])


def compare(a,b):
    u,v=a["beats"],b["beats"]
    assert u.shape==v.shape
    ua,va=(alerts(y,14) for y in (u,v))
    common=alerts(u&v,14)
    rec=dict(m14_up=(va-common).sum(),m14_down=(ua-common).sum(),m14_diff=(va-ua).mean(),
             m14_hit_up=((va-common)*b["hit"]).sum(),m14_hit_down=((ua-common)*a["hit"]).sum())
    for k in ("micro","hit","both","fp"):
        rec[k+"_up"]=int((~a[k]&b[k]).sum())
        rec[k+"_down"]=int((a[k]&~b[k]).sum())
    return rec


def reduce_arms(q):
    assert len(q)==6 and {r["product"] for r in q}==set(P)
    d={k:q[0][k] for k in "arm model side qsrc rsrc depth radius k".split()}
    for k in "n_pos n_neg n_tiny tp micro fp win tie near_win near_tie tiny_hit tiny_hit_alert null".split():
        d[k]=sum(r[k] for r in q)
    for k in "auc_all tiny_roc05 tiny_pixel m14 m14_hit v_norm h_norm".split():
        d[k]=np.mean([r[k] for r in q])
    d["expand_m19"]=sum(r["m19_tiny"] for r in q if r["product"] in EXPAND)
    return d


def tag(model,side,a,b,depth,r,k):
    return f"{model}.g{side}.q{a}.r{b}.b{depth}.h{r}.k{k}"


def pairs():
    for model in ("3B","7B"):
        for depth in D:
            def arm(side,q=None,b=None,r=1,k=None,d=depth):
                return tag(model,side,q or side,b or side,d,r,k or (2 if side==392 else 6))
            lo=arm(392)
            hi=arm(672)
            large=arm(672,392,392)
            small=arm(392,672,672)
            cases=dict(
                total=(lo,hi),
                joint_grid392=(lo,large),joint_grid672=(small,hi),
                true_detail=(large,hi),second_small=(lo,small),
                query_detail=(large,arm(672,672,392)),
                ref_detail=(large,arm(672,392,672)),
                query_given_ref=(arm(672,392,672),hi),
                ref_given_query=(arm(672,672,392),hi),
                more_search=(hi,arm(672,r=2)),
                more_search_small=(lo,arm(392,r=2)),
                no_search=(hi,arm(672,r=0)),
                no_search_small=(lo,arm(392,r=0)),
                fix_peak_count=(lo,arm(672,k=2)),
                extra_peaks=(arm(672,k=2),hi),
                match_neighborhood=(lo,arm(672,r=2)))
            if depth==20:
                cases["main"]=(lo,arm(672,d=23))
            for name,(a,b) in cases.items():
                yield model,depth,name,a,b


def main():
    sources={}
    for run in parents()[:24]:
        c=read(run,"design.json")
        t,p,side=c["model"],c["product"],str(c["side"])
        sources.setdefault(p,{}).setdefault(t,{})[side]=run
    quality=[];paired_data=[];invariants=[]
    cases=list(pairs())
    for p in P:
        samples={};by_arm={};ids=None
        for model,side in product(("3B","7B"),S):
            expired()
            m,s,name,rows,h,g,x=load(sources[p][model][str(side)])
            assert (m,s,name)==(model,side,p)
            order=[r["id"] for r in rows+h]
            ids=ids or order
            assert ids==order
            neg=g["neg"];pos=g["pos"];tiny=pos[g["tiny"][pos]]
            counts=mask_cells([rows[i] for i in pos],side//28)
            for i,j,idx,r in product(range(2),range(2),range(3),range(3)):
                depth=D[idx]
                for k in ([2] if side==392 else [2,6]):
                    key=tag(model,side,S[i],S[j],depth,r,k)
                    mat=x[:,i,j,idx,r]
                    z=reduce(mat,k)
                    d,obs=score(p,side,rows,g,counts,mat,key,k)
                    beats=z[tiny,None]>z[neg]
                    obs["beats"]=beats
                    w=alerts(beats,14)
                    d.update(model=model,qsrc=S[i],rsrc=S[j],depth=depth,radius=r,
                             m14=w.mean(),m14_hit=(w*obs["hit"]).mean(),
                             m19_tiny=alerts(beats,19).sum() if p in EXPAND else None,
                             normal_ties=len(neg)-len(np.unique(z[neg])))
                    quality.append(d)
                    by_arm[key]=d
                    samples[key]=obs
        for model,depth,case,a,b in cases:
            vals=compare(samples[a],samples[b])
            row=dict(product=p,model=model,depth=depth,comparison=case,left=a,right=b,**vals)
            for k in ["auc_all","tiny_roc05","tiny_pixel","m14_hit","win","tie"]:
                row["delta_"+k]=by_arm[b][k]-by_arm[a][k]
            assert abs(by_arm[b]["m14"]-by_arm[a]["m14"]-row["m14_diff"])<1.e-10
            paired_data.append(row)
        for model,depth in product(("3B","7B"),D):
            sub={v["comparison"]:v for v in paired_data if v["product"]==p and v["model"]==model and v["depth"]==depth}
            for col in ("m14_diff","delta_auc_all","delta_tiny_roc05","delta_tiny_pixel"):
                total=sub["total"][col]
                for u,v in [("joint_grid392","true_detail"),("second_small","joint_grid672")]:
                    assert abs(total-sub[u][col]-sub[v][col])<1e-10
                assert abs(sub["true_detail"][col]-sub["query_detail"][col]-sub["ref_given_query"][col])<1e-10
                assert abs(sub["true_detail"][col]-sub["ref_detail"][col]-sub["query_given_ref"][col])<1e-10
                invariants.append(dict(model=model,depth=depth,metric=col,product=p,total=total,
                    grid_given392=sub["joint_grid392"][col],detail_given672=sub["true_detail"][col],
                    query=.5*(sub["query_detail"][col]+sub["query_given_ref"][col]),
                    reference=.5*(sub["ref_detail"][col]+sub["ref_given_query"][col])))
    macro=[reduce_arms([r for r in quality if r["arm"]==a]) for a in by_arm]
    contrast=[];metrics=[]
    for model,depth,case,a,b in cases:
        parts=[r for r in paired_data if (r["left"],r["right"])==(a,b)]
        assert len(parts)==6
        d=dict(model=model,depth=depth,comparison=case,left=a,right=b)
        for k in "m14_up m14_down m14_hit_up m14_hit_down micro_up micro_down hit_up hit_down both_up both_down fp_up fp_down delta_win delta_tie".split():
            d[k]=sum(r[k] for r in parts)
        for k in "m14_diff delta_auc_all delta_tiny_roc05 delta_tiny_pixel delta_m14_hit".split():
            out=np.array([r[k] for r in parts])
            d[k]=out.mean()
            if k in ("m14_diff","delta_tiny_roc05"):
                lo=(out.sum()-out)/5
                d[k+"_min"]=lo.min()
                d[k+"_max"]=lo.max()
        contrast.append(d)
        if depth==20:
            print(model,case,*(round(d[k],4) for k in "m14_diff delta_tiny_roc05 delta_auc_all hit_up hit_down delta_win".split()))
            metrics.append(metric("S01","six-dev",model+"."+case,"delta_m14",d["m14_diff"],"fraction","contrasts.csv"))
    table("product.csv",quality)
    table("macro.csv",macro)
    table("paired.csv",paired_data)
    table("contrasts.csv",contrast)
    table("components.csv",invariants)
    dump_metrics(metrics)
    save("summary.json",dict(index=sources,n=506,paired=172,products=P,arms=len(macro),
                             grid="14x14 or 24x24 cells, four patch queries per cell",
                             caveat="Changing grid after source resize also changes interpolation and cell geometry.",
                             m14="Expected fraction beating a shared subset of 14 dev controls. Diagnostic only.",
                             m19="Expected count among 159 tiny on expanded four products; strict max of 19 dev controls."))


if __name__=="__main__":
    main()

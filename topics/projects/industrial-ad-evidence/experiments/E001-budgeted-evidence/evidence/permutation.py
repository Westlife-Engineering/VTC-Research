"""H02b. Preserve every budget count by product, original size and role.

Row zero is the observed allocation. All remaining rows are independent
permutations sharing a random ranking across policies. Conditional variation
of the assignment is distinct from uncertainty in a new product population.
"""
import csv
import numpy as np
from common import expired, save, parent_file, sha
from evidence.policy import P
from evidence.verify import groups
from scorecard import parents, read, table, roc_weights, dump_metrics, metric

R=4096
RULES=("band","z1","batch25.utility","batch25.risk","batch25.boundary","batch25.high",
       "batch50.utility","batch50.risk","batch50.boundary","online50.utility")


def tail(z,neg):
    """Many rows, matching scorecard.roc_weights exactly, including ties."""
    n=len(neg)
    i=(95*n+99)//100-1
    zs=z[:,neg]
    cut=np.partition(zs,i,axis=1)[:,i:i+1]
    frac=(.05*n-(zs>cut).sum(1,keepdims=True))/(zs==cut).sum(1,keepdims=True)
    assert -1e-9<=frac.min()<=frac.max()<=1+1e-9
    w=(z>cut).astype(float)+np.clip(frac,0,1)*(z==cut)
    assert np.abs(w[:,neg].mean(1)-.05).max()<1e-9
    return w


def ranks(n,m,p,reps=R):
    rng=np.random.default_rng(int(sha(("H02b/"+p).encode())[:12],16))
    parts=[slice(0,16),slice(16,n),slice(n,m)]
    ranks=rng.random((reps,m))
    for s in parts:
        ranks[:,s]=ranks[:,s].argsort(axis=1).argsort(axis=1)
    return parts,ranks.astype(np.int32)


def shuffle(parts,ranks,calls):
    go=np.zeros((len(ranks)+1,len(calls)),dtype=bool)
    go[0]=calls
    for s in parts:
        total=int(calls[s].sum())
        go[1:,s]=ranks[:,s]<total
        assert (go[:,s].sum(1)==total).all()
    return go


def evaluate(first,end,go,g):
    pos,neg=g["pos"],g["neg"]
    tiny=pos[g["tiny"][pos]]
    n=16+len(pos)+len(neg)
    ix=g["ix"]
    z=np.where(go,end,first)
    cuts=z[:,:16].max(1,keepdims=True)
    w=tail(z,neg)
    assert np.array_equal(w[0],roc_weights(z[0],neg))
    observed=z>cuts
    base=first>first[:16].max()
    fixed=z>cuts[0,0]
    cheap=z>first[:16].max()
    origin=first[None,:]>cuts
    # The called-images' response is replaced by the shift inferred from
    # their own assigned trainfit cohort. No second pass on a query.
    shifts=(go[:,:16]*(end-first)[:16]).sum(1)/np.maximum(1,go[:,:16].sum(1))
    mock=first[None,:]+go*shifts[:,None]
    shift_w=tail(mock,neg)
    changed=mock>mock[:,:16].max(1,keepdims=True)
    pair=(z[:,ix]-z[:,n:])
    row=dict(calls=go[:,16:n].sum(1),tiny_calls=go[:,tiny].sum(1),
             neg_calls=go[:,neg].sum(1),cut=cuts.ravel(),
             tiny=observed[:,tiny].sum(1),fp=observed[:,neg].sum(1),tp=observed[:,pos].sum(1),
             fixed_tiny=fixed[:,tiny].sum(1),fixed_fp=fixed[:,neg].sum(1),
             cheap_tiny=cheap[:,tiny].sum(1),cheap_fp=cheap[:,neg].sum(1),
             cut_tiny=origin[:,tiny].sum(1),cut_fp=origin[:,neg].sum(1),
             shift_tiny=changed[:,tiny].sum(1),shift_fp=changed[:,neg].sum(1),
             shift_roc05=shift_w[:,tiny].mean(1),tiny_roc05=w[:,tiny].mean(1),
             all_roc05=w[:,pos].mean(1),v_minus_h=w[:,ix].mean(1)-w[:,n:].mean(1),
             concordance=((pair>0)+.5*(pair==0)).sum(1))
    for k,b in (("tiny",tiny),("neg",neg)):
        for label,take in (("direct",go[:,b]),("other",~go[:,b])):
            row[k+"_"+label+"_up"]=((~base[b])&observed[:,b]&take).sum(1)
            row[k+"_"+label+"_down"]=(base[b]&(~observed[:,b])&take).sum(1)
        assert np.array_equal(row[k+"_other_up"]-row[k+"_other_down"],
                              ((origin[:,b].astype(int)-base[b])*(~go[:,b])).sum(1))
    return row


def record(arm,stats):
    d=dict(arm=arm)
    for key,v in stats.items():
        y=v[1:]
        d[key]=v[0]
        d[key+"_mean"]=y.mean()
        d[key+"_q025"],d[key+"_q975"]=np.quantile(y,[.025,.975])
        d[key+"_rank"]=((y<v[0]).sum()+.5*(y==v[0]).sum())/len(y)
    return d


def combine(data):
    return {k:np.mean([r[k] for r in data],axis=0) if k in (
        "cut","tiny_roc05","all_roc05","shift_roc05","v_minus_h") else sum(r[k] for r in data)
            for k in data[0]}


def main():
    root=parents()[0]
    old={(r["product"],r["arm"]):r for r in csv.DictReader(parent_file(root,"product.csv").open())}
    rows=[]; raw={};main_rows=[]
    for p in P:
        expired()
        x=read(root,p+".json")
        items,h,g,_=groups(p)
        assert x["ids"]==[r["id"] for r in items+h]
        assert all(r["width"]==r["height"]==1024 for r in items+h)
        parts,rank=ranks(len(items),len(x["ids"]),p)
        for rule in RULES:
            name="b20/"+rule
            calls=np.zeros(len(items)+len(h),dtype=bool)
            calls[x["calls"][name]]=True
            a,b=[np.asarray(x["base"]["b20"][k]) for k in ("first","end")]
            assert np.array_equal(np.where(calls,b,a),x["scores"][name])
            go=shuffle(parts,rank,calls)
            q=evaluate(a,b,go,g)
            original=old[p,name]
            for k1,k2 in [("calls","calls"),("tiny","micro"),("fp","fp"),("tiny_roc05","macro_tiny"),
                          ("cut","cut"),("neg_calls","neg_calls")]:
                assert abs(q[k1][0]-float(original[k2]))<1.e-10
            rows.append(dict(product=p,**record(name,q)))
            raw.setdefault(name,[]).append(q)
    deltas=[];metrics=[];curves=[]
    for name,group in raw.items():
        agg=combine(group)
        r=record(name,agg)
        main_rows.append(r)
        keys="calls tiny fp tp fixed_tiny fixed_fp cheap_tiny cheap_fp cut_tiny cut_fp shift_tiny shift_fp shift_roc05 tiny_roc05 all_roc05 concordance v_minus_h".split()
        for k in keys:
            curves.append(dict(arm=name,measure=k,observed=r[k],shuffle=r[k+"_mean"],
                               q025=r[k+"_q025"],q975=r[k+"_q975"],midrank=r[k+"_rank"]))
        for p,vals in zip((*P,"all"),[*group,agg],strict=True):
            deltas.append(dict(product=p,arm=name,**{k:v[0] for k,v in vals.items() if k!="cut"}))
        gap=r["tiny_roc05"]-r["tiny_roc05_mean"]
        metrics.append(metric("H02b","six-dev",name,"roc05_tiny_minus_shuffle",gap,"fraction","permutation.csv"))
        print(name, *(round(r[k],4) for k in "calls tiny fp tiny_mean fp_mean cut_tiny cut_fp cheap_tiny cheap_fp shift_roc05 tiny_roc05 tiny_roc05_mean tiny_roc05_q975".split()))
    table("permutation.csv",curves)
    table("observed.csv",deltas)
    table("wide.csv",main_rows)
    table("product.csv",rows)
    dump_metrics(metrics)
    save("summary.json",dict(source=root,repetitions=R,random="SHA256(H02b/product)[:12], shared order",
                             roles=["trainfit","dev","hidden"],n=506,fit=96,auxiliary=172,
                             first="392 b20 two-cell z",upgrade="average with 672 b23 six-cell z",
                             semantics=dict(tiny="using assignment-specific trainfit max",fixed="observed policy cut",
                                            cheap="actual scores with first-stage cut",cut="first-stage scores with policy cut",
                                            shift="add mean called-trainfit change by action, no new query evidence",
                                            concordance="sum paired wins with half ties",midrank="fraction strictly below + half ties"),
                             uncertainty="Conditional random assignment reference. No population or post-selection coverage."))


if __name__=="__main__":
    main()

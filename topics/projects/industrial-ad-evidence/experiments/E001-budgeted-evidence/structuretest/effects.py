"""D46b. Factorial comparisons over the same development queries."""
import numpy as np
from contrast.score import P
from scorecard import table


def report(by,paired):
    fields=["micro","fp","win","m14","roc05","m14_half2048","m14_cover2048",
            "pure_half2048","half2048","hit2048"]
    context=["aligned","AC","CA","context"]
    combine=["aligned","AS1","S1A","S1S1"]
    random=["S1A","S2A","S3A","S4A"]
    rows=[]
    changes=[]
    for p in P:
        b={r["signal"]:r for r in by if r["product"]==p and r["shape"]=="inverse" and r["begin"]}
        ctrl={r["signal"]:r for r in paired if r["product"]==p}
        contrasts=[("context",context),("strata1",combine)]
        if "pair" in b:
            contrasts.append(("pair",["aligned","AP","PA","pair"]))
        for comparison,signals in contrasts:
            x=np.array([[b[s][f] for f in fields] for s in signals])
            aa,ac,ca,cc=x
            q=.5*((aa-ca)+(ac-cc))
            r=.5*((aa-ac)+(ca-cc))
            np.testing.assert_allclose(q+r,aa-cc,atol=1.e-12)
            for effect,diff in [("AA-CC",aa-cc),("AA-CA",aa-ca),("AC-CC",ac-cc),("AA-AC",aa-ac),
                                ("CA-CC",ca-cc),("query",q),("reference",r),("interaction",aa-ca-ac+cc)]:
                rows.append(dict(product=p,comparison=comparison,effect=effect,**dict(zip(fields,diff,strict=True))))
        for signal,signals in [("context",["CA"]),("highest",["HA"]),("strata4",random)]:
            d=dict(product=p,against=signal)
            for f in fields:
                d[f]=b["aligned"][f]-np.mean([b[s][f] for s in signals])
            for f in ("priority_overlap","m14_common","m14_unilateral","alignedOnly_n","both_n",
                      "alignedOnly_contribution","both_contribution","otherOnly_contribution","neither_contribution"):
                d[f]=np.mean([ctrl[s][f] for s in signals])
            assert abs(d["m14_half2048"]-d["m14_common"]-d["m14_unilateral"])<1.e-12
            changes.append(d)
    for data,key in ((rows,["comparison","effect"]),(changes,["against"])):
        names=list(dict.fromkeys(tuple(d[f] for f in key) for d in data))
        for name in names:
            matches=[d for d in data if tuple(d[f] for f in key)==name]
            assert [d["product"] for d in matches]==list(P)
            total=dict(product="ALL",**dict(zip(key,name,strict=True)))
            for field in matches[0]:
                if field in total:
                    continue
                x=np.asarray([d[field] for d in matches])
                mean=field.startswith(("m14","roc","priority")) or field.endswith("_contribution")
                total[field]=x.mean() if mean else x.sum()
                if field in ("m14","m14_half2048"):
                    total[field+"_pos"]=(x>1.e-12).sum()
                    total[field+"_min5"]=(x.sum()-x.max())/5
            data.append(total)
    table("factor.csv",rows)
    table("controlled.csv",changes)


def sensitivity(by):
    from common import OUT
    from evidence.verify import groups
    details=[]
    for p in P:
        rows,_,g,_=groups(p)
        t=g["pos"][g["tiny"][g["pos"]]]
        neg=g["neg"]
        with np.load(OUT/(p+".npz")) as z:
            for row in by:
                if row["product"]!=p or row["shape"]!="inverse" or not row["begin"]:
                    continue
                prefix=row["route"]+"."
                s=z[prefix+"s"]
                half=z[prefix+"quality"][t-16,1,1,1]
                top=int(np.argmax(s[:16]))
                cut=float(s[top])
                nextcut=float(np.delete(s[:16],top).max())
                gain=(s[t]<=cut)&(s[t]>nextcut)
                more=(s[neg]<=cut)&(s[neg]>nextcut)
                assert (s[neg]>cut).sum()==row["fp"] and (s[t]>cut).sum()==row["micro"]
                details.append(dict(product=p,signal=row["signal"],top_index=top,cut=cut,second=nextcut,
                                    neg_at_or_above=(s[neg]>=cut).sum(),fp=row["fp"],micro=row["micro"],
                                    half=row["half2048"],add_tiny=gain.sum(),add_fp=more.sum(),
                                    add_half=(gain*half).sum(),n_tiny=len(t),n_neg=len(neg)))
    table("tops.csv",details)

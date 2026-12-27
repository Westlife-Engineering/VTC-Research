"""W01. Read role metadata only. Model-free idealized rank calculations."""
from collections import Counter
from math import comb,prod
from common import ROOT,PRODUCTS,EXPAND,P0_SHA,P1_SHA,save,sha,read_jsonl
from scorecard import table

TRANSFER=("toothbrush","pcb","woodstick","toy","toy_brick","switch")
LOCKS=dict(manifest=P0_SHA,extension=P1_SHA,extra="7c89dfaf7ec3d2bbb6cef81b4c7b21d83e20ddc1d4dec3da6502ed79486c54ad",
           trainfit="e0b09fdcc0675cb75141972af6db52241799083edd3effbf43cec4b85b206581",
           visibility="33094bfcf396128064c1fe5135ef897a00797b54ec39b4d01d301f3d0c8eb75a")


def data():
    rows=[]
    for stem,h in LOCKS.items():
        file=ROOT/"roles"/(stem+".jsonl")
        assert sha(file.read_bytes())==h
        rows.extend(read_jsonl(file))
    for key in ("group","id","source_id","file_sha256"):
        assert len({r[key] for r in rows})==len(rows)
    assert len({(r.get("rgb_schema","size_and_rgb"),r["rgb_sha256"]) for r in rows})==len(rows)
    assert {r["product"] for r in rows}==set(PRODUCTS+EXPAND+TRANSFER)
    lookup={r["id"]:r for r in rows}
    mates=set()
    for row in rows:
        p=row["product"]
        role=row["role"]
        assert row["camera"]=="C1" and row["e003"]!="confirmation"
        assert row.get("cohort","initial")==("initial" if p in PRODUCTS else "expand" if p in EXPAND else "transfer")
        assert role in ("extra","trainfit","fit","ref","cal","holdout","dev","hidden")
        if role in ("extra","trainfit"):
            assert row["e003"]=="train" and row["official_pool"]=="train"
        if role in ("dev","holdout","fit","hidden"):
            assert row["e003"] not in ("bank","calibration")
        if role in ("dev","holdout","hidden") or role=="fit" and p in PRODUCTS:
            assert row["official_pool"]=="test"
        else:
            assert row["official_pool"]=="train"
        if role not in ("dev","holdout"):
            assert not row["label"]
        if role=="hidden":
            dst=lookup[row["matched_id"]]
            assert dst["role"]=="dev" and dst["product"]==p and dst["label"]
            assert dst["id"] not in mates and row["object_anomalous"]
            mates.add(dst["id"])
        assert not row["tiny"] or row["label"]
    return rows


def count(rows,p):
    q=[x for x in rows if x["product"]==p]
    group=q[0].get("cohort","initial")
    rec=dict(product=p,cohort=group)
    roles=Counter(x["role"] for x in q)
    assert roles["extra"]==8 and roles["trainfit"]==16
    assert roles["fit"]==(0 if p in TRANSFER else 16)
    assert (roles["holdout"]>0)==(p in PRODUCTS+TRANSFER)
    assert (roles["dev"]>0)==(p in PRODUCTS+EXPAND)
    rec.update({k:roles[k] for k in ("ref","extra","trainfit","fit","cal","hidden")})
    for k in ("cal","holdout","dev"):
        part=[r for r in q if r["role"]==k]
        for label in ("bank","calibration","design","train"):
            rec[k+"_e003_"+label]=sum(r["e003"]==label for r in part)
        if k!="cal":
            n=sum(r["label"] for r in part)
            tiny=sum(int(r["tiny"]) for r in part)
            rec.update({f"{k}_normal":len(part)-n,f"{k}_all":n,f"{k}_tiny":tiny,f"{k}_other":n-tiny})
    return rec


def ordinal(n,k,m):
    # Continuous iid reference model. With F the normal CDF, 1-F(X_(k)) is Beta(n+1-k,k).
    a=n+1-k
    def survival(x):
        return sum(comb(n,i)*x**i*(1-x)**(n-i) for i in range(a))
    lo,hi=0.,1.
    for _ in range(65):
        x=(lo+hi)/2
        if survival(x)>.05:
            lo=x
        else:
            hi=x
    out=dict(n=n,k=k,ideal_marginal=a/(n+1),ideal_prob_fpr_gt05=survival(.05),ideal_fpr_p95=hi)
    if m:
        # Integrate the m-trial probability of zero alarms over that random threshold.
        out.update(test_normal=m,one_fp=1/m,zero_fp_prob=prod((k+i)/(n+1+i) for i in range(m)),
                   zero_fp_upper_if_fixed=1-.05**(1/m))
    return out


def main():
    rows=data()
    tab=[count(rows,p) for p in PRODUCTS+EXPAND+TRANSFER]
    table("roles.csv",tab)
    order=[]
    for x in tab:
        n=x["cal"]
        for rule in ("default","plus"):
            k=(95*(n+int(rule=="plus"))+99)//100
            assert k==n-1+int(rule=="plus")
            order.append(dict(product=x["product"],rule=rule,**ordinal(n,k,x["holdout_normal"])))
    table("thresholds.csv",order)
    tmp=ordinal(16,16,0)
    cohort=[]
    for group in ("initial","expand","transfer"):
        q=[r for r in tab if r["cohort"]==group]
        r={k:sum(x[k] for x in q) for k,v in q[0].items() if type(v)==int}
        cohort.append(dict(cohort=group,products=len(q),**r))
    assert sum(r["dev_normal"] for r in tab)==231 and sum(r["dev_all"] for r in tab)==275
    assert sum(r["dev_tiny"] for r in tab)==213 and sum(r["hidden"] for r in tab)==172
    table("cohorts.csv",cohort)
    save("summary.json",dict(roles=cohort,temporary=tmp,locks=LOCKS,unique_groups=len(rows),
                             rasters=0,scope="metadata only, historical exact RGB checks depend on digest schema",
                             assumptions="continuous iid normal scores, no inference about realized false alerts"))


if __name__=="__main__":
    main()

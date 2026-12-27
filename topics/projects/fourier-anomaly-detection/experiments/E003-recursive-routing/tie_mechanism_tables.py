"""Check paired sums on D81 strata and report separately normalized angular components."""
from collections import Counter,defaultdict
from math import isclose

from reference_tables import Export


def ratio(x,y):
    return x/y if y else None


def close(x,y):
    return isclose(x,y,rel_tol=1.e-11,abs_tol=1.e-11)


def publish():
    ex=Export("D81")
    s=ex.source("D81","summary.json")
    book=ex.source("D81","orders.json")
    items=ex.source("D81","products.csv")
    strata=ex.source("D81","strata.csv")
    pairs=ex.source("D81","pairs.csv")
    prior=ex.source("D77","orders.json")
    assert s["orders_sha"]==ex.sources["D81/orders.json"]["sha256"]
    assert len(items)==216 and len(strata)==216*36 and len(pairs)==108*36
    assert len(book)==27 and book.keys()==prior.keys()
    methods=s["methods"]
    assert len(methods)==8 and s["controls"]==54
    for key,record in book.items():
        for m in ("origin","reverse"):
            for k in ("positions","positions_sha","neighbors_sha"):
                assert record["methods"][m][k]==prior[key]["methods"][m][k]
        old=None
        for j in range(0,8,2):
            a,b=[record["methods"][m]["positions"] for m in methods[j:j+2]]
            assert len(set(a))==len(set(b))==4608
            joined=sorted(a+b)
            if old is not None:assert joined==old
            old=joined
    cols=("dataset","product","method","subset")
    store={}
    total=defaultdict(Counter)
    for r in strata:
        key=tuple(r[k] for k in cols)
        assert key not in store
        d,p,m,t=key
        rec={k:float(v) for k,v in r.items() if k not in cols}
        assert rec["changed"]<=rec["cells"] and rec["valid"]<=rec["cells"]
        assert rec["rank_same"]==rec["other_prefix"]+10*rec["all_ten"]
        if m=="origin" or (m=="reverse" and t=="identical"):assert rec["delta"]==rec["changed"]==0
        if m=="reverse" and t=="substituted":assert rec["cells"]==rec["changed"]
        store[key]=rec
        v=total[d,m,t]
        v.update(rec)
        if rec["cells"]:
            v.update(positive=int(rec["delta"]>1.e-12),negative=int(rec["delta"]< -1.e-12),products=1)
    splits=[["top","bottom"],["left","right"],["low_norm","high_norm"],
            ["identical","substituted","exchanged","more","fewer"],[f"row_{i:02d}" for i in range(24)]]
    for r in items:
        d,p,m=[r[k] for k in cols[:3]]
        row=store[d,p,m,"all"]
        assert close(row["error"],row["cells"]*float(r["mean_error"]))
        assert close(row["delta"],row["error"]-store[d,p,"origin","all"]["error"])
        for names in splits:
            for k,value in row.items():
                assert close(value,sum(store[d,p,m,t][k] for t in names)),(d,p,m,names,k)
    data=[]
    for (d,m,t),v in sorted(total.items()):
        parent=total[d,m,"all"]
        if not v["cells"]:continue
        x={k:ratio(v[k],v["valid"]) for k in ("norm","parallel","orthogonal_sq","absolute_orthogonal_sq")}
        data.append(dict(dataset=d,method=m,subset=t,**{k:int(v[k]) for k in
                         ("products","cells","valid","changed","higher","lower","hits","first_same","rank_same",
                          "all_ten","positive","negative")},mean_error=v["error"]/v["cells"],
                         mean_delta=v["delta"]/v["cells"],total_delta=v["delta"],
                         contribution=ratio(v["delta"],parent["delta"]),**x))
    contrast=defaultdict(Counter)
    for r in pairs:
        d,p,a,b,t=[r[k] for k in ("dataset","product","first","second","subset")]
        c=contrast[d,a,b,t]
        h,i,j,k=[store[d,p,m,t] for m in ("origin","reverse",a,b)]
        n=int(r["cells"])
        assert n==h["cells"]==i["cells"]==j["cells"]==k["cells"]
        assert h["hits"]+i["hits"]==j["hits"]+k["hits"]
        delta=float(r["gain"])
        assert close((h["error"]+i["error"]-j["error"]-k["error"])/2,delta)
        if n:
            c.update(cells=n,products=1,gain=delta,favorable=int(r["favorable"]),adverse=int(r["adverse"]),
                     positive=int(delta>1.e-12),negative=int(delta< -1.e-12))
    compared=[]
    for (d,a,b,t),v in sorted(contrast.items()):
        if v["cells"]:compared.append(dict(dataset=d,first=a,second=b,subset=t,**v,mean_gain=v["gain"]/v["cells"]))
    assert sum(v["cells"] for (d,m,t),v in total.items() if t=="all" and m=="origin")==486144
    ex.add("products",items)
    ex.add("components",data)
    ex.add("comparison",compared)
    ex.add("per_product",(r for r in pairs if r["subset"]=="all"))
    ex.end()


if __name__=="__main__":publish()

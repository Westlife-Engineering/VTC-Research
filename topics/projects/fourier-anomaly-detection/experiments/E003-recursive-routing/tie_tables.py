"""D77. Separate the initially uncovered minority and the already represented majority."""
from collections import Counter,defaultdict
import hashlib
import numpy as np

from reference_tables import Export


def main():
    ex=Export("D77")
    s=ex.source("D77","summary.json")
    book=ex.source("D77","orders.json")
    prior=ex.source("D74","orders.json")
    data=ex.source("D77","products.csv")
    cells=ex.source("D77","changes.csv")
    assert s["controls"]==len(book)==27 and s["orders_sha"]==ex.sources["D77/orders.json"]["sha256"]
    assert len(data)==108 and len(cells)==756
    by={(r["dataset"],r["product"],r["method"]):r for r in data}
    assert len(by)==len(data)
    for key,v in book.items():
        origin=v["methods"]["origin"]
        for k in ("positions","positions_sha","merger_sha"):
            assert origin[k]==prior[key]["methods"]["vote_quota"][k]
        ds,p=key.split("/",1)
        for method,item in v["methods"].items():
            r=by[ds,p,method]
            d=item["diagnostic"]
            assert d["groups"]==origin["diagnostic"]["groups"]
            assert sum(i*f for i,f in enumerate(d["hist"]))==int(r["retained"])==d["retained"]
            assert int(r["none_ten"])==d["hist"][0] and int(r["all_ten"])==d["hist"][10]
            assert d["unavoidable_zero"]<=d["none_ten"]<=d["initial_zero"]
            assert all(r[k]==str(x) for k,x in item["metrics"].items())
            indices=np.array(item["positions"],dtype=np.int64)
            assert hashlib.sha256(indices.tobytes()).hexdigest()==item["positions_sha"]
    groups=defaultdict(Counter)
    counts="cells retained first_same rank_same none_ten all_ten zero_relief zero_new higher lower fewer more".split()
    fields="initial_zero coverable_zero covered_zero boundary_rows boundary_selected boundary_ambiguous strict_rows changed_vs_origin".split()
    means="mean_error p95_error mean_delta p95_delta".split()
    for r in cells:
        ds,p,m,g=(r[k] for k in ("dataset","product","method","subset"))
        n=int(r["cells"])
        if not n:continue
        v=groups[ds,m,g]
        v["products"]+=1
        v.update({k:int(r[k]) for k in counts})
        for k in means:
            v[k]+=float(r[k])*n
        for k in ("mean_delta","p95_delta"):
            if float(r[k])<0:v[k+"_negative"]+=1
            if float(r[k])>0:v[k+"_positive"]+=1
        if g=="all":
            z=by[ds,p,m]
            v.update({k:int(z[k]) for k in fields})
            assert all(r[k]==z[k] for k in counts+means)
    result=[]
    for (ds,m,g),v in sorted(groups.items()):
        if g=="all":
            assert v["cells"]==groups[ds,m,"strict_hit"]["cells"]+groups[ds,m,"initial_zero"]["cells"]
            assert v["retained"]==groups[ds,"origin",g]["retained"]
            assert v["zero_relief"]-v["zero_new"]==groups[ds,"origin",g]["none_ten"]-v["none_ten"]
        r=dict(dataset=ds,method=m,subset=g,products=v["products"],**{k:v[k] for k in counts})
        for k in means:r["weighted_product_"+k]=v[k]/v["cells"]
        for k in ("mean_delta","p95_delta"):
            for sign in ("negative","positive"):
                col=k+"_"+sign
                r[col]=v[col]
        if g=="all":r.update({k:v[k] for k in fields})
        result.append(r)
    ex.add("groups",result)
    ex.add("products",data)
    ex.add("changes",cells)
    ex.end()


if __name__=="__main__":main()

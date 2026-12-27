"""Compare identity availability, exact GPU matches, residual directions and token overlap."""
from collections import Counter,defaultdict
from itertools import combinations
import hashlib
import sys
import numpy as np

from control import E,get,sha
from reference_tables import Export
from study import info

WHOLE=("random","cover","identity","direction")
METHODS=("random","random_quota","vote","vote_quota")


def support():
    ex=Export("D74")
    data=ex.source("D74","products.csv")
    book=ex.source("D74","orders.json")
    base=ex.source("D71","orders.json")
    summary=ex.source("D74","summary.json")
    assert summary["sha256"]==ex.sources["D74/orders.json"]["sha256"]
    assert summary["rows"]==844*576 and summary["control_checks"]==len(book)==len(base)==27
    rows={(r["dataset"]+"/"+r["product"],r["method"]):r for r in data}
    assert len(rows)==len(data)==108
    total=defaultdict(Counter)
    compare=[]
    for key,u in book.items():
        ds,p=key.split("/",1)
        a=base[key]
        n=u["n"]
        assert all(u[k]==a[k] for k in ("n","merger_sha","ordered_id_hash","stamp"))
        plans=u["methods"]
        assert set(plans)==set(METHODS)
        assert abs(u["identity_error"]-a["methods"]["identity"]["metrics"]["mean_error"])<1.e-9
        positions={}
        metrics={}
        for m in METHODS:
            t=plans[m]
            r=rows[key,m]
            pos=np.asarray(t["positions"],dtype=np.int64)
            assert len(pos)==4608 and np.all(np.diff(pos)>0) and 0<=pos[0]<pos[-1]<n*576
            assert hashlib.sha256(pos.tobytes()).hexdigest()==t["positions_sha"]
            owners=np.bincount(pos//576,minlength=n)
            x=t["metrics"]
            assert all(r[k]==str(v) for k,v in x.items())
            assert x["rows"]==n*576 and x["slots"]==n*5760 and t["raw_bytes"]==33030144
            assert (x["min_quota"],x["max_quota"])==(owners.min(),owners.max())
            assert 0<=x["rank_same"]<=x["retained"]<=x["slots"] and x["first_same"]<=x["rank_same"]
            assert x["retained"]<=plans["vote"]["metrics"]["retained"]
            if m.endswith("quota"):
                assert owners.min()==owners.max()==4608//n
            g=total[ds,m]
            g.update(products=1,images=n,bytes=t["raw_bytes"],unused=u["unused"],full_fallback=u["full_fallback"])
            names=("rows","slots","retained","first_same","none_ten","all_ten","rank_same","kth_ties",
                   "fallback","hit_images","boundary_rows","boundary_selected","boundary_ambiguous")
            g.update({k:x[k] for k in names})
            g["min_owner"]=min(g["min_owner"],int(owners.min())) if g["products"]>1 else int(owners.min())
            g["max_owner"]=max(g["max_owner"],int(owners.max()))
            for k in ("mean_error","first_excess"):
                g[k]+=x[k]*x["rows"]
            positions[m]=set(pos)
            metrics[m]=x
        for m in WHOLE:
            t=a["methods"][m]
            positions["whole_"+m]={i*576+j for i in t["indices"] for j in range(576)}
            metrics["whole_"+m]=t["metrics"]
        assert metrics["vote"]["retained"]>=metrics["whole_identity"]["retained"]
        pairs=[(b,a) for a,b in combinations(METHODS,2)]+[(a,"whole_"+b) for a in METHODS for b in WHOLE]
        for m,ref in pairs:
            compare.append(dict(dataset=ds,product=p,candidate=m,reference=ref,
                           shared=len(positions[m]&positions[ref]),
                           **{k:metrics[m][k]-metrics[ref][k] for k in ("retained","first_same","none_ten","all_ten","mean_error")}))
    fitted=[]
    for (d,m),c in sorted(total.items()):
        assert c["rows"]==576*c["images"] and c["slots"]==10*c["rows"]
        for k in ("mean_error","first_excess"):c[k]/=c["rows"]
        fitted.append(dict(dataset=d,method=m,**c,slot_pct=100*c["retained"]/c["slots"],
                           first_pct=100*c["first_same"]/c["rows"],none_pct=100*c["none_ten"]/c["rows"]))
    ex.add("products",data)
    ex.add("comparisons",compare)
    ex.add("fitted",fitted)
    ex.end()


def online(tag):
    assert tag in ("R71","R74")
    ex=Export(tag+"x")
    methods=WHOLE if tag=="R71" else METHODS
    kind="fixed_bank" if tag=="R71" else "fixed_rows"
    root,f,_,_=info(tag)
    path=root/"arm_checks.json"
    review=root/"review.json"
    counts=get(review)["details"]
    assert sha(path)==counts["arm_checks"] and not counts["interference"]
    ex.sources[tag+"/arm_checks.json"]=dict(source=root.name,review=sha(review),sha256=sha(path),
                                           generator=sha(E/"vote_tables.py"))
    d=get(path)
    assert d["repeated"]==288 and d["images"]==12221 and d["low"]==9299 and counts["arm_rows"]==48884
    fit=ex.source("D"+tag[1:],"orders.json")
    assert f["config"]["arms"]==[tag.lower()+"_"+m for m in methods]
    for p,x in fit.items():
        for m in methods:
            entry=d["methods"][p][m]
            for k in ("merger_sha","positions_sha","raw_bytes"):assert x["methods"][m][k]==entry[k]
            if tag=="R74":
                assert np.bincount(np.asarray(x["methods"][m]["positions"])//576,minlength=x["n"]).tolist()==entry["owners"]
    for name in ("summary","products","strata"):
        rows=d[name]
        assert sum(r["images"] for r in rows)==48884 and sum(r["low"] for r in rows)==4*9299
        for r in rows:
            if not r["low"]:continue
            assert r["slots"]==r["low"]*5760 and r["selected"]==r["low"]*192
            assert r["valid"]<=r["cells"] and r["slots_same"]<=r["slots_present"] and 0<=r["direction_error"]<=2
            assert sum(r["hist_"+str(i)] for i in range(11))==r["cells"]
            assert sum(i*r["hist_"+str(i)] for i in range(11))==r["slots_same"]
            assert r["retained"]==r["slots_same"]/r["slots"]
        if tag=="R74" and name!="strata":ex.add(name,rows)
    oracle={}
    for report in ("datasets","products"):
        for r in ex.source("D75",report+".csv"):
            if r["branch"]!="L" or r["dataset"]=="ALL":continue
            k=(r["dataset"],r["product"],r["role"],r["size"],int(r["neighbors"]),r["method"])
            assert k not in oracle
            oracle[k]=int(r["slots"]),int(r["retained"])
    outputs=[]
    for split,fields in (("products",("dataset","product","role","arm")),("summary",("dataset","role","arm"))):
        by=defaultdict(Counter)
        for r in d[split]:
            for size in (["all"] if split=="products" or r["role"]!="A" else ["all",r["size"]]):
                k=tuple(r[t] for t in fields)+(size,)
                by[k].update({name:v for name,v in r.items() if type(v) in (float,int)})
        for k,v in sorted(by.items()):
            index=dict(zip((*fields,"size"),k,strict=True))
            arm=index["arm"]
            method=arm[4:]
            assert method in methods
            key=(index["dataset"],index.get("product","ALL"),index["role"],index["size"])
            ten,limit=oracle[key+(10,kind)]
            cells,limit1=oracle[key+(1,kind)]
            assert cells==v["low"]*576==v["cells"] and ten==10*cells==v["slots"]
            assert v["first_present"]<=limit1 and v["slots_present"]<=limit
            if tag=="R71":
                assert oracle[key+(10,method)]==(ten,v["slots_present"])
                assert oracle[key+(1,method)]==(cells,v["first_present"])
            def ratio(a,b):
                return a/b if b else None
            keys="images low high cells slots selected valid slots_present slots_same slots_rank first_present first_same shared set_changed loss_sum fallback full_fallback".split()
            keys+=["hist_0","hist_10","any_gain","any_loss","all_gain","all_loss","hit_gain","hit_loss"]
            row=dict(**index,**{k:v[k] for k in keys},limit_ten=limit,limit_one=limit1,
                     lost_in_search=v["slots_present"]-v["slots_same"],first_lost=v["first_present"]-v["first_same"],
                     slot_pct=ratio(100*v["slots_same"],ten),first_pct=ratio(100*v["first_same"],cells),
                     direction=ratio(v["loss_sum"],v["valid"]),selection_pct=ratio(100*v["shared"],v["selected"]))
            for key in ("kept","added","removed"):
                for name in ("loss_sum","valid","cells","slots_same","first_same"):
                    row[key+"_"+name]=v[key+"_"+name]
                row[key+"_error"]=ratio(v[key+"_loss_sum"],v[key+"_valid"])
            outputs.append(row)
    ex.add("actual",[r for r in outputs if "product" not in r])
    ex.add("by_product",[r for r in outputs if "product" in r])
    ex.end()


if __name__=="__main__":
    for tag in sys.argv[1:]:
        if tag=="D74":support()
        else:online(tag)

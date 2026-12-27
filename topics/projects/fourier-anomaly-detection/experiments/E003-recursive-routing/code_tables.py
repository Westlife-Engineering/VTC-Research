"""D79 and R79. Verify the actual per-product encodings and index/value interventions."""
from collections import Counter,defaultdict
import sys

from control import E,get,sha
from study import info
from reference_tables import Export

MODES=("raw4","mixed4","raw8","mixed8")
ARMS=["r79_"+m for m in (*MODES,"index","center")]


def support():
    ex=Export("D79")
    book=ex.source("D79","orders.json")
    q=ex.source("D79","products.csv")
    s=ex.source("D79","summary.json")
    assert s["orders_sha"]==ex.sources["D79/orders.json"]["sha256"]
    assert len(book)==27 and s["images"]==844 and s["rows"]==486144 and list(MODES)==s["modes"]
    assert len(q)==len({(r["dataset"],r["product"],r["mode"]) for r in q})==108
    groups=defaultdict(Counter)
    for r in q:
        ds,p,m=r["dataset"],r["product"],r["mode"]
        b=book[ds+"/"+p]
        t=b["methods"][m]
        assert t["meta"]==s["metadata"][m] and all(str(v)==r[k] for k,v in t.items() if k!="meta")
        assert int(r["bits"])==t["meta"]["bits"] and int(r["mixed"])==int(t["meta"]["mixed"])
        assert b["n"]==int(r["n"]) and t["rows"]==b["n"]*576==t["cosine_rows"] and not t["zero_rows"]
        assert t["raw_bytes"]==t["rows"]*7168==t["decoded_bytes"]//2
        assert t["bytes"]==t["rows"]*t["meta"]["row_bytes"]
        assert b["merger_sha"]==t["raw_sha"] and t["meta"]["scale_bytes_per_row"]==0
        for name in (ds,"ALL"):
            g=groups[name,m]
            g.update(products=1,images=b["n"],rows=t["rows"],raw=t["raw_bytes"],packed=t["bytes"],
                     restored=t["decoded_bytes"],zeros=t["zero_codes"],endpoints=t["endpoint_codes"],
                     cosine=t["rows"]*t["cosine_mean"])
            g["min_cosine"]=min(g.get("min_cosine",1.),t["cosine_min"])
    result=[]
    for (ds,m),g in sorted(groups.items()):
        meta=s["metadata"][m]
        if ds=="ALL":
            assert g["rows"]==s["rows"] and g["raw"]==s["original_bytes"]
        result.append(dict(dataset=ds,mode=m,**g,mean_cosine=g["cosine"]/g["rows"],
                           zero_pct=100*g["zeros"]/(g["rows"]*3584),bits=meta["bits"],
                           endpoint_pct=100*g["endpoints"]/(g["rows"]*3584),
                           cpu_table_bytes=meta["cpu_table_bytes"],cuda_table_bytes=meta["cuda_table_bytes"]))
    ex.add("fitted",result)
    ex.add("products",q)
    ex.end()


def divide(a,b):
    return a/b if b else None


def online():
    ex=Export("R79x")
    root,f,_,_=info("R79")
    assert f["config"]["arms"]==ARMS
    review=root/"review.json"
    path=root/"arm_checks.json"
    c=get(review)["details"]
    assert sha(path)==c["arm_checks"] and not c["interference"]
    ex.sources["R79/arm_checks.json"]=dict(source=root.name,review=sha(review),sha256=sha(path),
                                           generator=sha(E/"code_tables.py"))
    d=get(path)
    assert c["arm_rows"]==73326 and d["images"]==12221 and d["low"]==9299 and d["repeated"]==432
    book=ex.source("D79","orders.json")
    assert {p:v["methods"] for p,v in book.items()}==d["methods"]
    loads=d["loads"]
    assert len(loads)==len({(r["shard"],r["product"]) for r in loads})==c["code_loads"]
    for r in loads:
        m=d["methods"][r["product"]]
        assert r["code_bytes"]==sum(t["bytes"] for t in m.values())
        assert r["unit_bytes"]==sum(t["decoded_bytes"] for t in m.values())
    for k in ("summary","products","strata"):
        rows=d[k]
        assert sum(r["images"] for r in rows)==73326 and sum(r["low"] for r in rows)==9299*6
        assert sum(r.get("code_upload",0) for r in rows)==sum(t["code_bytes"] for t in loads)
        for r in rows:
            if not r["low"]:continue
            assert r["slots_present"]==r["slots"]==r["low"]*5760
            assert r["first_present"]==r["cells"]==r["low"]*576 and r["selected"]==192*r["low"]
            assert r["hist_10"]==r["all_ten"] and r["hist_0"]==r["none_ten"]
            assert sum(r[f"hist_{j}"]*j for j in range(11))==r["slots_same"]
            assert r["same_set"]+r["set_changed"]==r["low"] and r["same_order"]<=r["same_set"]
            if r["arm"]=="r79_center":
                assert r["slots_rank"]==r["slots"] and r["first_same"]==r["cells"]
    keys="images low high cells slots selected valid slots_same slots_rank first_same shared set_changed loss_sum fallback full_fallback".split()
    keys+="none_ten all_ten all_rank same_order same_set mixed4_shared mixed4_set_changed any_gain any_loss all_gain all_loss hit_gain hit_loss".split()
    for name,src,spec in (("actual","summary",["dataset","role"]),("by_product","products",["dataset","product","role"])):
        groups=defaultdict(Counter)
        for r in d[src]:
            for size in (["all",r["size"]] if src=="summary" and r["role"]=="A" else ["all"]):
                g=tuple(r[t] for t in spec)+(size,r["arm"])
                groups[g].update({key:v for key,v in r.items() if type(v) in (int,float)})
        result=[]
        for idx,r in sorted(groups.items()):
            tags=dict(zip((*spec,"size","arm"),idx,strict=True))
            base=groups[idx[:-1]+("r79_mixed4",)]
            assert (r["low"],r["high"])==(base["low"],base["high"])
            if tags["arm"]=="r79_index":
                assert all(r[k]==base[k] for k in ("first_same","slots_same","slots_rank","none_ten","all_ten"))
            row=dict(**tags,**{k:r[k] for k in keys},slot_pct=divide(100*r["slots_same"],r["slots"]),
                     rank_pct=divide(100*r["slots_rank"],r["slots"]),first_pct=divide(100*r["first_same"],r["cells"]),
                     direction=divide(r["loss_sum"],r["valid"]),selection_pct=divide(100*r["shared"],r["selected"]),
                     mixed4_pct=divide(100*r["mixed4_shared"],r["selected"]))
            for part in ("kept","removed","added"):
                for k in ("loss_sum","valid","cells","slots_same","first_same"):row[part+"_"+k]=r[part+"_"+k]
                row[part+"_error"]=divide(r[part+"_loss_sum"],r[part+"_valid"])
            result.append(row)
        ex.add(name,result)
    ex.add("loads",loads)
    ex.end()


if __name__=="__main__":
    for tag in sys.argv[1:]:
        {"D79":support,"R79":online}[tag]()

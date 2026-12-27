"""R67. Final objective and set overlap for each committed query, no timing inference."""
from collections import Counter,defaultdict
from control import E,get,sha
from reference_tables import Export
from study import info


def publish():
    ex=Export("R67")
    root,f,_,_=info("R67")
    path=root/"arm_checks.json"
    review=root/"review.json"
    meta=get(review)["details"]
    assert sha(path)==meta["arm_checks"] and not meta["interference"]
    ex.sources["R67/arm_checks.json"]=dict(source=root.name,review=sha(review),sha256=sha(path),
                                            generator=sha(E/"facility_tables.py"))
    d=get(path)
    assert meta["decision_steps"]==d["steps"]==12221*(384*4+192*3)
    assert d["images"]==12221 and meta["repeated"]==d["repeated"]==504
    assert meta["arm_rows"]==12221*7
    groups=defaultdict(Counter)
    products=defaultdict(Counter)
    rows=d["summary"]
    for r in rows:
        arm=r["arm"]
        steps=384 if "reverse" in arm else 192
        n=r["images"]
        assert 0<=r["zeros"]<=r["steps"]==steps*n
        assert 0<=r["end_a"]<=r["end_raw"] and r["cap_strict"]+r["cap_equal"]<=384*n
        assert 0<=r["all_strictly_better"]<=r["own_different"]<=steps*n
        assert r["overlap_j"]<=192*n and r["first_add_j"]<=(0 if steps==384 else n)
        vals={k:v for k,v in r.items() if type(v) in (int,float)}
        key=(r["dataset"],r["role"],arm)
        for size in ("all",r["size"]) if r["role"]=="A" else ("all",):
            groups[(*key,size)].update(vals)
        products[(*key,r["product"])].update(vals)
    def report(table,last):
        for (ds,role,arm,cat),v in sorted(table.items()):
            n=v["images"]
            removal="reverse" in arm
            yield dict(dataset=ds,role=role,arm=arm,**{last:cat},**v,
                       first_kind="removed" if removal else "added",
                       first_rank_mean=v["first_rank"]/n,first_j_pct=None if removal else 100*v["first_add_j"]/n,
                       equal_forward_pct=100*v["equal_forward"]/n,selection_a_mean=v["selected_a"]/(192*n),
                       overlap_j_pct=100*v["overlap_j"]/(192*n),overlap_forward_pct=100*v["overlap_forward"]/(192*n),
                       overlap_reverse_pct=100*v["overlap_reverse"]/(192*n),end_a_mean=v["end_a"]/n,
                       end_raw_mean=v["end_raw"]/n,max_uncovered_mean=v["max_uncovered"]/n,
                       cap_strict_pct=100*v["cap_strict"]/(384*n),zero_step_pct=100*v["zeros"]/v["steps"])
    assert len(groups)==70 and len(products)==378
    assert sum(v["images"] for k,v in groups.items() if k[-1]=="all")==meta["arm_rows"]
    assert sum(r["steps"] for r in rows)==meta["decision_steps"]
    ex.add("summary",report(groups,"size"))
    ex.add("products",report(products,"product"))
    ex.add("strata",rows)
    ex.end()


if __name__=="__main__":publish()

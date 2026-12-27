"""R68/R73/R82. Common post-hoc c18 stratification, retaining the different meanings of each sum."""
from collections import Counter,defaultdict
import sys
from control import E,get,sha
from reference_tables import Export
from study import info


def aggregate(rows,condition,names,product):
    out=defaultdict(Counter)
    fields=["dataset"]+(["product"] if product else [])+["role","size","branch",*names]
    for r in rows:
        for size in (["all"] if product or r["role"]!="A" else ("all",r["size"])):
            for branch in (["all"] if product else ("all",r[condition])):
                items=dict(r,size=size,branch=branch)
                v=out[tuple(items[k] for k in fields)]
                v.update({k:x for k,x in r.items() if k!="peak_abs" and type(x) in (int,float)})
                if "peak_abs" in r:v["peak_abs"]=max(v["peak_abs"],r["peak_abs"])
    for key,v in sorted(out.items()):
        yield dict(zip(fields,key,strict=True)),v


def overlap(v,n,reference):
    a=v[reference+"_changed"]
    b=v[reference+"_displaced"]
    assert 0<=a<=n and a<=b<=192*a
    return {reference+"_pct":100.*(1.-b/(192*n)),reference+"_delta":v[reference+"_score_delta"]/n}


def balance(row,v):
    n=v["images"]
    assert v["negative"]+v["zero"]+v["positive"]==191*n
    assert v["tied_steps"]<=191*n and v["first_ties"]<=575*n
    assert abs(v["gram_mean_sq"]-v["mean_sq"])<=2.e-5*n
    if row["arm"] not in ("r68_x","r68_ten"):
        assert v["mean_sq"]==v["one_mean_sq"] and v["selected_energy"]==v["one_selected_energy"]
    extra={}
    for ref in ("signed","a192","parent"):extra.update(overlap(v,n,ref))
    for k in ("mean_sq","gram_mean_sq","selected_energy","all_energy","all_centered_energy",
              "selected_centered_energy","one_mean_sq","one_selected_energy","first_score","last_dot"):
        extra["avg_"+k]=v[k]/n
    for k in ("negative","zero","positive","tied_steps"):extra[k+"_pct"]=100*v[k]/(191*n)
    return extra


def grid(row,v):
    n=v["images"]
    assert v["remaining"]==384*n and v["exact"]<=v["remaining"]
    assert v["updates"]+n==v["steps"] and v["increases"]<=190*n
    assert v["max_abs"]<=v["peak_abs"]*n+1.e-8
    assert v["mean_abs"]<=v["max_abs"]+1.e-8
    assert v["overlap_"+row["arm"][4:]]==192*n
    extra={k+"_pct":100*b/(192*n) for k,b in v.items() if k.startswith("overlap_")}
    for k in ("mean_abs","max_abs","mean_distance","mean_squared_distance","selected_min","last_error",
              "changed_steps","increases","reassignments","first_ties"):
        extra["avg_"+k]=v[k]/n
    return dict(**extra,avg_selected_a=v["selected_a"]/(192*n),exact_pct=100*v["exact"]/(384*n))


def pivot(row,v):
    n=v["images"]
    assert v["selected"]==192*n and v["unselected"]==384*n
    assert v["weight_exhausted"]+v["rank_exhausted"]+v["coverage_exhausted"]==v["fallback_images"]
    assert 0<=v["fallback_images"]<=n and 0<=v["rank"]<=192*v["rank_images"]
    assert 0<=v["selected_a"]<=v["total_a"]+1.e-8
    extra={k+"_pct":100*b/(192*n) for k,b in v.items() if k.startswith("shared_")}
    for k in ("first_a","last_a","last_novelty","last_score","energy","weighted_energy","peak_energy",
              "line_energy_one","line_energy_x","line_energy_ten","first_rows","first_images","ten_rows","ten_images"):
        extra["avg_"+k]=v[k]/n
    return dict(**extra,avg_selected_a=v["selected_a"]/(192*n),avg_a=v["total_a"]/(576*n))


def publish(tag):
    updater={"R68":balance,"R73":pivot,"R82":grid}[tag]
    ex=Export(tag)
    root,f,_,_=info(tag)
    arms=f["config"]["arms"]
    path=root/"arm_checks.json"
    review=root/"review.json"
    c=get(review)["details"]
    assert sha(path)==c["arm_checks"] and not c["interference"]
    ex.sources[tag+"/arm_checks.json"]=dict(source=root.name,review=sha(review),sha256=sha(path),
                                           generator=sha(E/"single_tables.py"))
    d=get(path)
    condition="c18" if tag=="R73" else "parent_branch"
    expected=len(arms)
    assert d["images"]==12221 and d["repeated"]==c["repeated"]==72*expected
    assert c["arm_rows"]==12221*expected
    values=d["summary"]
    assert sum(r["images"] for r in values)==expected*12221
    assert sum(r["images"] for r in values if r[condition]=="L")==expected*9299
    assert {r[condition] for r in values}=={"L","H"}
    assert {r["arm"] for r in values}==set(arms)
    rows,groups,products=[],[],[]
    for prod in (True,False):
        for key,v in aggregate(values,condition,["arm"],prod):
            item=dict(**key,**v,**updater(key,v))
            if prod:products.append(item)
            elif key["branch"]=="all":rows.append(item)
            else:groups.append(item)
    assert len(products)==expected*27*2 and sum(r["images"] for r in rows if r["size"]=="all")==expected*12221
    ex.add("summary",rows)
    ex.add("by_branch",groups)
    ex.add("products",products)
    if tag=="R73":
        pairs=[]
        assert sum(r["images"] for r in d["pairs"])==12221*21
        for key,v in aggregate(d["pairs"],condition,["left","right"],False):
            assert v["same_order"]+v["order_changed"]==v["images"] and v["same_order"]<=v["same_set"]
            pairs.append(dict(**key,**v,overlap=100*v["shared"]/v["selected"],
                              first_change=v["first_difference"]/v["order_changed"] if v["order_changed"] else None))
        ex.add("pairs",pairs)
    ex.end()


if __name__=="__main__":
    for tag in sys.argv[1:]:publish(tag)

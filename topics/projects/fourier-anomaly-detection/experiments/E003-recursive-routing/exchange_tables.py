"""Report swapped coordinates, connected block intervals and retrieval-fit exchange."""
from collections import Counter,defaultdict
from reference_tables import Export,summary,flow_checks
from tables import LIMIT


def grouped(items,keys,digits,expand=False):
    groups=defaultdict(Counter)
    for row in items:
        k=tuple(row[x] for x in keys)
        counts={x:int(row[x]) for x in digits}
        groups[k].update(counts)
        if expand:
            assert k[-1]!="all"
            groups[k[:-1]+("all",)].update(counts)
    for k,c in sorted(groups.items()):
        yield dict(**dict(zip(keys,k,strict=True)),**c)


def retrieval():
    ex=Export("G38")
    m=ex.source("G38","summary.json")
    assert m["witness_changed"]==0 and m["witness_max_abs"]==0
    assert m["g22_checks"]==8*12221 and m["original_checks"]==2*12221
    rows=list(grouped(ex.source("G38","dispatch.csv"),["dataset","role","arm","parent","size"],
                      ["images","original_high","high","changed","to_high","to_low"],True))
    for v in rows:
        assert v["changed"]==v["to_high"]+v["to_low"]
        assert v["high"]==v["original_high"]+v["to_high"]-v["to_low"]
        v["flip_pct"]=v["changed"]*100/v["images"]
    counts=Counter()
    for v in rows:
        if v["size"]=="all":
            counts[v["arm"],v["parent"]]+=v["images"]
    assert counts=={(a,b):12221 for a,bs in m["comparisons"].items() for b in bs}
    ex.add("dispatch",rows)
    ex.add("pairs",(summary(r) for r in ex.source("S38","summary.json")["pairs"] if r["dataset"]!="equal"))
    flow_checks(ex,"I38")
    ex.end()


def coordinates():
    ex=Export("D23h")
    d=ex.source("D23h","summary.json")
    ex.add("totals",d["totals"])
    donors=ex.source("D23h","donors.csv")
    assert sum(int(r["nonself"]) for r in donors)==12221
    columns=["images","reference_alarm","fixed_alarm","alarm","threshold_change","ref_any","any_hit",
             "ref_all","all_hit","fixed_rescued","fixed_lost","recal_rescued","recal_lost",
             "rows","shared","displaced","changed_set","first_kept","first_unchanged"]
    by=["dataset","role","branch","recipient_size"]
    ex.add("donors",grouped(donors,[*by,"donor_size"],[*columns,"nonself"]))
    bands=list(grouped(ex.source("D23h","bins.csv"),[*by,"arm"],
                 [*columns,"full_bin_rows","partial_bin_rows","bin_max_displaced","band_count_delta",
                  "peak_in_parent","peak_in_arm","peak_retained","max_a_preserved"]))
    assert sum(v["images"] for v in bands)==12221*4
    for v in bands:
        assert v["rows"]==v["displaced"]+v["shared"]==v["images"]*192
        v["displaced_per_image"]=v["displaced"]/v["images"]
        if v["arm"]=="r23_bin":
            assert v["displaced"]<=v["bin_max_displaced"] and v["band_count_delta"]==0
    ex.add("bands",bands)
    ps=ex.source("S23","summary.json")
    ex.add("pairs",(summary(r) for r in ps["pairs"] if r["dataset"]!="equal"))
    flow_checks(ex,"I23")
    z=ex.source("L23","summary.json")
    rows=[]
    for r in z["pairs"]:
        q=next(t for t in ps["pairs"] if all(t[k]==r[k] for k in ("dataset","candidate","reference")))
        for k in LIMIT:
            assert abs(q[k]["point"]-r[k]["point"])<1.e-9 and r[k]["valid"]==2000
            u=r["support"][k]
            rows.append(dict(dataset=r["dataset"],metric=k,**r[k],individual_lo=q[k]["lo"],
                             individual_hi=q[k]["hi"],**{field:u[field] for field in
                             ("blocks","effective_blocks","changed_blocks","largest","groups","denominator")}))
    ex.add("connected",rows)
    ex.add("blocks",({k:v for k,v in t.items() if k not in ("block_sizes","cycle_sizes")} for t in z["totals"]))
    ex.end()


if __name__=="__main__":
    coordinates()
    retrieval()

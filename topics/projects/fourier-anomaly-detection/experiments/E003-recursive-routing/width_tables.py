"""R56. Compare quarter-width banks and quarter-row controls with aligned weights."""
from collections import Counter,defaultdict
import math
from reference_tables import Export,flow_checks,summary


def reduce(rows,fields,variables):
    groups=defaultdict(Counter)
    for row in rows:
        key=tuple(row[f] for f in fields)
        for size in (row["size"],"all"):
            part=groups[key+(size,)]
            for name in variables:
                if row[name]!="":part[name]+=float(row[name])
    for k,c in sorted(groups.items()):
        yield dict(zip([*fields,"size"],k,strict=True)),c


def count(meta,c):
    p=4 if meta["kind"] in ("C","W") and "arm" not in meta else 1
    n=int(c["images"])
    assert n%p==0
    return dict(**meta,phases=p,observations=n,images=n//p)


def main():
    ex=Export("G56")
    meta=ex.source("G56","summary.json")
    assert meta["images"]==12221 and meta["g22_checks"]==24442 and meta["support_queries"]==844
    gates=ex.source("G56","gates.csv")
    ex.add("products",gates)
    fields=["dataset","role","kind"]
    metrics="max_rise second_rise refit_max_rise refit_second_rise risk risk_ref fixed_risk risk_delta abs_difference".split()
    score={"score_delta","score_absolute"}
    variables=list(gates[0])[7:]
    for k in ("references","middle_bytes","full_middle_bytes"):variables.remove(k)
    for name,groups in [("gates",fields),("phases",fields+["phase","arm"])]:
        result=[]
        for key,c in reduce(gates,groups,variables):
            row=count(key,c)
            for what in ("original","fixed","projection","typical","whole","paired"):
                if what=="paired" and key["kind"]!="W":
                    assert what+"_high" not in c
                    continue
                target="fixed_high" if what=="projection" else "high"
                assert c[target]==c[what+"_high"]+c[what+"_up"]-c[what+"_down"]
                assert c[what+"_changed"]==c[what+"_up"]+c[what+"_down"]
            for k,v in c.items():
                if k=="images":continue
                if k in metrics:row["mean_"+k]=v/c["images"]
                elif k in score:
                    assert c["score_images"]>0
                    row["mean_"+k]=v/c["score_images"]
                else:
                    assert v==int(v)
                    row[k]=int(v)
            assert c["score_changed"]<=c["original_changed"]
            result.append(row)
        assert sum(x["observations"] for x in result if x["size"]=="all")==10*(844+12221)
        ex.add(name,result)
    cells=ex.source("G56","cells.csv")
    measures=list(cells[0])[9:]
    assert measures[:2]==["images","cells"]
    result=[]
    for key,c in reduce(cells,fields+["field","layer"],measures):
        row=count(key,c)
        n=int(c["cells"])
        assert n==c["images"]*(576 if key["field"]=="grid" else 2)
        for prefix in ("raw_",""):
            assert sum(c[prefix+k] for k in ("same","positive","negative"))==n
            assert abs(c[prefix+"error"])<=c[prefix+"absolute"]*1.000002+1.e-10
            assert c[prefix+"absolute"]/n<=math.sqrt(c[prefix+"square"]/n)*1.000002+1.e-10
        row.update(cells=n,**{k:c[k]/n for k in measures[2:]})
        result.append(row)
    assert sum(x["observations"] for x in result if x["size"]=="all")==80*(844+12221)
    ex.add("cells",result)
    ex.add("pairs",(summary(r) for r in ex.source("S56","summary.json")["pairs"] if r["dataset"]!="equal"))
    flow_checks(ex,"I56")
    ex.end()


if __name__=="__main__":main()

"""Recompute G50, G51 and G53 compact tables from verified image-level studies."""
from collections import Counter,defaultdict
from math import isclose
import sys

from library_tables import pooled
from reference_tables import Export,flow_checks,summary


def tap(ex,meta):
    assert meta["images"]==12221 and meta["binary_checks"]==6*12221
    assert meta["full_fork_checks"]==meta["full_binary_checks"]==24442
    rows=ex.source("G50","flows.csv")
    ex.add("products",rows)
    group="dataset role arm old_branch new_branch old_action new_action".split()
    counts="images set_changed score_changed order_changed binary_set_changed to_b from_b".split()
    scores="risk_delta score_delta abs_delta binary_score_delta".split()
    result=[]
    for name,c in pooled(rows,group,counts+scores):
        n=int(c["images"])
        assert c["score_changed"]<=c["set_changed"]<=n
        if name["old_branch"]==name["new_branch"]:
            assert c["set_changed"]==c["order_changed"]==c["score_changed"]==0
        if name["new_branch"]!="B":
            assert c["binary_set_changed"]==c["binary_score_delta"]==0
        result.append(dict(**name,**{k:int(c[k]) for k in counts},
                           **{"mean_"+k:c[k]/n for k in scores}))
    assert sum(r["images"] for r in result if r["size"]=="all")==6*12221
    ex.add("changes",result)


def phase(ex,meta):
    assert meta["images"]==meta["g42_checks"]==meta["g45_checks"]==12221 and meta["support_queries"]==844
    rows=ex.source("G51","gates.csv")
    ex.add("products",rows)
    group="dataset role kind".split()
    counts=("images union collision high same_peaks both_peaks overlap_peaks same_peak_set same_peak_order "
            "original_high original_changed original_up original_down fixed_high fixed_changed fixed_up fixed_down "
            "paired_high paired_changed paired_up paired_down").split()
    moments="risk risk_ref risk_delta fixed_risk max_rise second_rise".split()
    for filename,keys,number in (("gates",group,4),("phases",group+["phase","arm"],1)):
        results=[]
        for name,c in pooled(rows,keys,counts+moments):
            n=int(c["images"])
            assert n%number==0
            for b in ("original","fixed","paired"):
                assert c[b+"_changed"]==c[b+"_up"]+c[b+"_down"]
                assert c["high"]==c[b+"_high"]+c[b+"_up"]-c[b+"_down"]
            assert c["same_peak_order"]<=c["same_peak_set"]<=n
            assert 0<=c["both_peaks"]*2<=c["same_peaks"]<=2*n
            if name["kind"]=="C": assert c["paired_changed"]==0
            results.append(dict(**name,**{k:int(c[k]) for k in counts},phases=number,
                           distinct_images=n//number,mean_union=c["union"]/n,
                           **{"mean_"+k:c[k]/n for k in moments}))
        assert sum(r["images"] for r in results if r["size"]=="all")==8*(844+12221)
        ex.add(filename,results)
    cells=ex.source("G51","cells.csv")
    values=list(cells[0])[list(cells[0]).index("images"):]
    result=[]
    pairs=defaultdict(dict)
    for name,c in pooled(cells,group+["field"],values):
        n=int(c["cells"])
        assert c["images"]%4==0 and n==c["images"]*(576 if name["field"]=="grid" else 2)
        assert isclose(c["total_sq"],c["marginal_sq"]+2*c["cross"],rel_tol=2.e-6,abs_tol=1.e-10)
        pairs[name["dataset"],name["role"],name["size"],name["field"]][name["kind"]]=c
        row=dict(**name,images=int(c["images"]),cells=n,phases=4,
                 **{"per_cell_"+k:c[k]/n for k in values if k not in ("images","cells","max_error","second_error")},
                 **{"mean_"+k:c[k]/c["images"] for k in ("max_error","second_error")})
        result.append(row)
    for pair in pairs.values():
        x,y=pair["C"],pair["D"]
        for k in ["images","cells","marginal_sq"]+[key+"_"+str(j) for key in ("error","same","square") for j in (8,16,24)]:
            assert k in x and k in y and isclose(x[k],y[k],rel_tol=2.e-6,abs_tol=1.e-10),k
    assert sum(r["images"] for r in result if r["size"]=="all")==16*(844+12221)
    ex.add("cells",result)


def coincidence(ex,meta):
    assert meta["images"]==12221 and meta["simple_checks"]==122210 and meta["support_queries"]==844
    rows=ex.source("G53","signals.csv")
    ex.add("products",rows)
    group="dataset role arm".split()
    counts="images high prior changed up down separate_only unique pairs exceedances merger_exceeds max_count".split()
    result=[]
    by_key={}
    for name,c in pooled(rows,group,counts):
        assert c["high"]==c["prior"]+c["up"]-c["down"] and c["changed"]==c["up"]+c["down"]
        assert 0<=c["unique"]<=c["high"]<=c["pairs"]<=6*c["high"]
        k=(name["dataset"],name["role"],name["size"],name["arm"])
        assert k not in by_key
        by_key[k]=c
        result.append(dict(**name,**{k:int(c[k]) for k in counts},multiple=int(c["high"]-c["unique"])))
    assert sum(r["images"] for r in result if r["size"]=="all")==4*12221
    layers=ex.source("G53","pairs.csv")
    traces=defaultdict(Counter)
    layer_results=[]
    for name,c in pooled(layers,group+["first","second"],"images active exclusive local any".split()):
        k=(name["dataset"],name["role"],name["size"],name["arm"])
        assert 0<=c["exclusive"]<=c["active"]<=by_key[k]["high"] and 0<=c["local"]<=c["any"]
        traces[k].update(c)
        layer_results.append(dict(**name,**{f:int(v) for f,v in c.items()}))
    for key,c in by_key.items():
        q=traces[key]
        assert q["exclusive"]==c["unique"] and q["images"]==6*c["images"] and q["active"]==c["pairs"]
        ds,role,size,arm=key
        assert c["high"]+c["separate_only"]==by_key[ds,role,size,arm.replace("local","any")]["high"]
        assert c["high"]<=by_key[ds,role,size,arm.replace("_2","_1")]["high"]
    ex.add("signals",result)
    ex.add("layer_pairs",layer_results)


def main(tag):
    ex=Export(tag)
    meta=ex.source(tag,"summary.json")
    {"G50":tap,"G51":phase,"G53":coincidence}[tag](ex,meta)
    ex.add("pairs",(summary(r) for r in ex.source("S"+tag[1:],"summary.json")["pairs"] if r["dataset"]!="equal"))
    flow_checks(ex,"I"+tag[1:])
    ex.end()


if __name__=="__main__":
    for tag in sys.argv[1:]: main(tag)

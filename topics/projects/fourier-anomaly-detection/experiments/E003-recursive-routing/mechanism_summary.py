"""Compact registered evidence for the residual, dispersion and within-cell controls."""
from collections import Counter,defaultdict
from statistics import median
import sys

from reference_tables import Export,project,summary
from tables import LIMIT


def d05c():
    e=Export("D05c")
    origin=e.source("D05c","summary.json")
    assert origin["S05_intervals"]==48 and origin["I05_rows"]==32 and origin["S05_cutoffs"]==216
    effect=e.source("D05c","effects.csv")
    products=e.source("D05c","products.csv")
    ranks=e.source("D05c","ranks.csv")
    rows=[]
    for key in sorted({(r["dataset"],r["candidate"]) for r in products}):
        test=lambda r:(r["dataset"],r["candidate"])==key
        prod=[r for r in products if test(r)]
        sub=[r for r in prod if r["identified"]=="True"]
        available=[float(r["mu_point"]) for r in sub if r["mu_point"]]
        tau=[float(r["tau_b"]) for r in ranks if test(r) and r["contrast"]=="cal" and r["tau_b"]]
        assert len(tau)==len(available)>0
        width=[float(r["width_delta"]) for r in sub if r["width_delta"]]
        for endpoint in ("tiny_recall","recall"):
            scores=[float(r["actual_win"])-float(r["parent_win"]) for r in ranks if test(r)
                    and r["contrast"]==endpoint and r["parent_win"] and r["actual_win"]]
            rows.append(dict(dataset=key[0],candidate=key[1],endpoint=endpoint,products=len(prod),
                        normal_pairs_products=len(tau),tau_min=min(tau),tau_median=median(tau),tau_max=max(tau),
                        median_shift=median(available),positive_shift=sum(x>0 for x in available),
                        wider_over_1e_6=sum(x>1.e-6 for x in width),wider_strict=sum(x>0 for x in width),
                        win_products=len(scores),win_up=sum(x>0 for x in scores),win_down=sum(x<0 for x in scores),
                        win_diff_pp=100*sum(scores)/len(scores) if scores else None))
    assert len(effect)==origin["rows"]["effects"] and len(rows)==16
    e.add("effects",effect)
    e.add("rank_summary",rows)
    e.add("products",products)
    e.add("ranks",(r for r in ranks if int(r["pairs"])))
    e.end()


def g35():
    import diffuse_replay as dr
    e=Export("D35")
    x=e.source("D35","summary.json")
    g=e.source("G35","summary.json")
    assert x["rows"]==12221*8 and x["flow_checked"]==6*8 and x["cuts"]==27*8
    assert g["new_forwards"]==0 and g["checked"]==12221*3
    e.add("totals",e.source("D35","region.csv"))
    e.add("branches",e.source("D35","groups.csv"))
    products=e.source("D35","products.csv")
    e.add("flips",(r for r in products if r["size"]!="calibration" and int(r["rescued"])+int(r["lost"])))
    e.add("sources",g["sources"])
    score=e.source("S35","summary.json")
    e.add("direct",(summary(r) for r in score["pairs"] if r["dataset"]!="equal" and
                    r["candidate"] in dr.SPECS and r["reference"] in dr.SPECS))
    e.end()


def g37():
    e=Export("G37")
    g=e.source("G37","summary.json")
    s=e.source("S37","summary.json")
    i=e.source("I37","summary.json")
    f=e.source("G37","fits.json")
    assert g["new_forwards"]==0 and g["original_checks"]==g["g10_checks"]==12221*2
    assert i["verified_endpoints"]==6*len(s["design"]["pairs"])
    counts=defaultdict(Counter)
    for r in g["transitions"]:
        for p in ("all",r["product"]):
            c=counts[r["dataset"],p,r["role"],r["arm"]]
            c["images"]+=r["n"]
            c[r["parent_branch"]+r["branch"]]+=r["n"]
    reports=[]
    for (d,p,role,a),v in sorted(counts.items()):
        x=v["LH"]+v["HL"]
        assert sum(v[k] for k in ("LL","HH","LH","HL"))==v["images"]
        reports.append(dict(dataset=d,product=p,role=role,arm=a,images=v["images"],
                       low_to_high=v["LH"],high_to_low=v["HL"],changed=x,
                       high=v["LH"]+v["HH"],original_high=v["HL"]+v["HH"],pct=100*x/v["images"]))
    assert sum(r["images"] for r in reports if r["product"]=="all")==12221*8
    e.add("gates",reports)
    e.add("templates",(dict(product=p,mode=m,support=v["n"],bytes=v["center_bytes"],loo_high=v["no_mean"]["high"],
                           center_sha=v["center_sha"],loo_sha=v["loo_sha"]) for p,fit in f.items() for m,v in fit["modes"].items()))
    e.add("pairs",(summary(r) for r in s["pairs"] if r["dataset"]!="equal" and
                   r["reference"] not in ("A192","ag","b6_p_bin")))
    e.add("changes",(r for r in e.source("I37","flow.csv") if r["reference"] in
                            ("e17_p_no_mean","c18_p_j","r37_shift_j","r37_shift_ub")))
    e.end()


if __name__=="__main__":
    for tag in sys.argv[1:]:
        {"D05c":d05c,"D35":g35,"G37":g37}[tag]()

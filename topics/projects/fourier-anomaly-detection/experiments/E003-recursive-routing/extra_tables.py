"""Compact evidence for R12 and R13."""
import sys
from reference_tables import Export,flow_checks,summary,project,P,M


def joint():
    ex=Export("D12")
    s=ex.source("D12","summary.json")
    fields="dataset role size arm reference images winners a_lt_d a_eq_d a_gt_d same_set same_order common_rows overlap_rate mean_replaced mean_prefix zero_gt_changed_set gt_same_order score_up score_down coverage_n coverage_up coverage_down"
    records=[]
    for r in s["rows"]:
        assert r["winners"]==r["images"]*191
        assert r["a_lt_d"]+r["a_eq_d"]+r["a_gt_d"]==r["winners"]
        assert 0<=r["same_order"]<=r["same_set"]<=r["images"]
        records.append(project(r,fields.split()))
    assert sum(v["images"] for v in records if v["size"]=="all")==6*12221
    ex.add("selection",records)
    flow_checks(ex,"I12")
    ex.end()


def replica():
    ex=Export("I13")
    entries=ex.source("D13","overlap.csv")
    assert len(entries)==54
    ex.add("overlap",entries)
    results=ex.source("S13","summary.json")
    primary=[]
    for r in results["pairs"]:
        if r["dataset"]!="equal" and r["candidate"].endswith("_s314159") and (
                r["reference"] in (P,M,"ag",r["candidate"].split("_s314159")[0])):
            primary.append(summary(r))
    assert len(primary)==28
    ex.add("replication",primary)
    flow_checks(ex,"I13")
    ex.end()


def signs():
    ex=Export("N16")
    read=ex.source("N16","summary.json")
    assert read["draws"]==2000 and read["checks"]==24
    for name,count in [("strata",108),("cells",72),("effects",36)]:
        data=ex.source("N16",name+".csv")
        assert len(data)==count
        ex.add(name,data)
    ex.end()


def dual():
    ex=Export("I15")
    flow_checks(ex,"I15")
    ex.end()


if __name__=="__main__":
    for key in sys.argv[1:]:
        {"D12":joint,"I13":replica,"N16":signs,"I15":dual}[key]()

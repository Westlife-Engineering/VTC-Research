"""D29a sparse gate accounting. Read registered costs and compare with U20 full audit."""
from reference_tables import Export
from tables import project
from study import sha, path_for, info, get


def main():
    report=Export("D29a")
    summary=report.source("D29a","summary.json")
    costs=report.source("D29a","costs.csv")
    assert sha(path_for("D29a","out/costs.csv"))==summary["costs"]
    assert summary["checked"]==12221 and summary["decisions"]==12221*24
    key=lambda r:(r["dataset"],r["role"],r["cap"],r["guard"],r["method"])
    summary_rows={key(r):r for r in summary["aggregates"]}
    assert len(summary_rows)==len(summary["aggregates"])==96
    for (ds,role,c,g,m),r in summary_rows.items():
        assert r["full_bytes"]>0 and r["host_upload"]<=r["gpu_upload"]<=r["full_bytes"]
        if m=="two_then_partners":
            base=summary_rows[ds,role,c,g,"two"]
            assert r["prefix_exit"]==base["prefix_exit"] and r["gpu_upload"]==base["gpu_upload"]
            assert r["fallback"]<=base["fallback"]
            assert r["checks"]==base["checks"]+r["round_two"]
            assert r["images"]-r["prefix_exit"]==base["checks"]
        if g=="ideal" and m in ("partners","two_then_partners"):
            assert r["fallback"]==0
    root,_,_,_=info("U20")
    src=root/"arm_checks.json"
    assert sha(src)==get(root/"review.json")["details"]["arm_checks"]
    checked=0
    for a in get(src)["totals"]:
        if a["arm"]!="u20_host":continue
        r=summary_rows[a["dataset"],a["role"],8,"guarded","two"]
        assert all(a[k]==r[k] for k in ("images","prefix_exit","fallback","host_scan_min"))
        assert a["host_query"]==r["query_bytes"] and a["saved"]==r["full_bytes"]-r["host_upload"]
        checked+=1
    assert checked==4
    report.sources["U20/arm_checks.json"]=dict(source=root.name,sha256=sha(src))
    report.add("all",summary["aggregates"])
    report.add("by_size",(r for r in costs if r["product"]=="ALL" and r["size"]!="all" and r["guard"]=="guarded"))
    fields="dataset role product size cap method images checks queries fallback prefix_exit round_two query_p95 query_p99 query_max pairs_pct host_pct gpu_pct min_scan_pct".split()
    report.add("by_product",(project(r,fields) for r in costs if r["product"]!="ALL" and r["method"]=="two_then_partners" and r["guard"]=="guarded"))
    report.end()


if __name__=="__main__":main()

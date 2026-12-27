"""D61. Split summaries by endpoint, keeping complete per-dataset tables and product witnesses."""
from reference_tables import Export


def main():
    ex=Export("D61")
    m=ex.source("D61","summary.json")
    s=ex.source("D61","summary.csv")
    assert m["single_checks"]==844*24 and m["references"]==844
    assert 0<=m["max_risk_gap"]<1.e-9 and m["min_abs_margin_original_mad"]>1.e-9
    ex.add("numerics",[{k:m[k] for k in ("single_checks","references","max_risk_gap","min_abs_margin_original_mad")}])
    for key in ("effects","interactions","components"):
        chosen=[r for r in s if r["kind"]==key and r["product"]=="ALL"]
        columns=[k for k in chosen[0] if k!="kind" and any(r[k] for r in chosen)]
        ex.add(key,[{k:r[k] for k in columns} for r in chosen])
    samples=[r for r in s if r["kind"]=="interactions" and r["product"]!="ALL"
             and r["Q"]=="0" and r["W"] in ("0","") and r["event"]=="gate" and r["size"] in ("A","calibration","tiny")]
    assert len(samples)==27*2*3
    names="dataset product size design images eligible donor_images changed up down left_only right_only either joint_only cancel_left cancel_right cancel_both".split()
    ex.add("products",[{k:r[k] for k in names} for r in samples])
    for r in s:
        if r["kind"]=="interactions" and int(r["eligible"]):
            assert sum(int(r[k]) for k in ("left_only","right_only","either","joint_only"))==int(r["changed"])
            assert sum(int(r[k]) for k in ("changed","stable","cancel_left","cancel_right","cancel_both"))==int(r["donor_images"])
    ex.end()


if __name__=="__main__":main()

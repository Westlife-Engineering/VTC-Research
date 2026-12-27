"""Publish directional counts and compact spatial evidence from registered studies."""
from __future__ import annotations
import sys
from reference_tables import Export


def half(tag):
    ex=Export(tag)
    s=ex.source(tag,"summary.json")
    pairs=s["pairs"]
    assert s["images"]==12221 and s["verified_endpoints"]==len(pairs)*6
    assert s["product_endpoints"]==len(pairs)*81
    rows=ex.source(tag,"branches.csv")
    assert len(rows)==16*len(pairs)
    assert sum(int(r["images"]) for r in rows)==12221*len(pairs)
    for row in rows:
        if not int(row["intervened"]):
            assert not any(int(row[k]) for k in ("set_change","order_change","fixed_alarm_flip","score_change"))
    ex.add("branches",rows)
    products=ex.source(tag,"products.csv")
    focus=("dataset","product","size","branch","candidate","reference","images","set_change","score_change",
           "mask_change","mask_added","mask_removed","coverage_change","mean_displaced","mean_score_delta",
           "ref_equal","equal","ref_alarm","fixed_alarm","alarm","fixed_rescued","fixed_lost",
           "rescued","lost","tie_flip","same_score_flip","threshold_effect")
    # Include all cells with any flip (at common or own threshold), including cancellation.
    ex.add("flips",({k:r[k] for k in focus} for r in products if r["size"]!="calibration" and
                    any(int(r[k]) for k in ("fixed_alarm_flip","threshold_effect","rescued","lost"))))
    tails=ex.source(tag,"thresholds.csv")
    assert len(tails)==len(pairs)*27
    ex.add("thresholds",tails)
    ex.end()


def material():
    ex=Export("D27a");s=ex.source("D27a","summary.json")
    assert s["attempt"]=="D27a" and len(s["products"])==27
    rows=[]
    for key,p in s["products"].items():
        n=p["binding"]["n"]
        full=n*576*3584*2
        assert p["means_bytes"]==8*576*3584*4 and p["members_bytes"]==n*576*2
        rows.append(dict(product=key,n=n,source_rows=n*576,centers=8*576,singleton=p["singleton"],
                         largest=p["largest"],full_bytes=full,means_bytes=p["means_bytes"],
                         added_fraction=p["means_bytes"]/full,offline_members=p["members_bytes"],
                         matched_file=key in s["deduplicated"]))
    assert sum(x["means_bytes"] for x in rows)==s["means_bytes"]
    ex.add("composition",rows)
    ex.end()


def peaks():
    ex=Export("D26p")
    s=ex.source("D26p","summary.json")
    rows=ex.source("D26p","peaks.csv")
    assert sum(int(r["images"]) for r in rows)==s["rows"]
    ex.add("peaks",rows)
    ex.end()


if __name__=="__main__":
    for tag in sys.argv[1:]:
        if tag=="D26p":peaks()
        elif tag=="D27a":material()
        else:half(tag)

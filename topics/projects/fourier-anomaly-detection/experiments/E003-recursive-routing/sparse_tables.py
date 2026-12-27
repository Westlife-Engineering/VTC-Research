"""U31. Count actual uploaded bytes, retry scans and query visits against U20."""
from collections import Counter,defaultdict
import numpy as np
from arm_checks import same,VISUAL,EVIDENCE
from control import E,get,sha
from physical_tables import MIDDLE,MERGER
from reference_tables import Export
from runio import rows
from study import info
from verify_run import readlines


def source(ex,tag):
    root,f,s,paths=info(tag)
    path=root/"arm_checks.json"
    review=root/"review.json"
    assert sha(path)==get(review)["details"]["arm_checks"]
    assert f["config"]["samples"]==["A","calibration"] and not f["config"]["cache_run"]
    ex.sources[tag+"/arm_checks.json"]=dict(source=root.name,sha256=sha(path),review=sha(review),
             analysis=sha(E/"sparse_tables.py"))
    return get(path)["totals"],paths


def cost(row,first,second):
    n=row["prefix_n"]+row["suffix_n"]
    assert row["prefix_n"]==8 and n in (12,32) and first in (0,2)
    assert first+second<=576 and row["suffix_uploaded"]==bool(first)
    assert row["bank_bytes"]==n*MERGER+(n if first else 8)*MIDDLE
    return 3*2304*(8*2304+(n-8)*(4*(first+second)+2304*int(row["fallback"])))


def publish():
    ex=Export("U31")
    prior,previous=source(ex,"U20")
    real,paths=source(ex,"U31")
    sim=ex.source("D29a","summary.json")["aggregates"]
    expected={(r["dataset"],r["role"]):r for r in sim if r["cap"]==8 and r["guard"]=="guarded"
              and r["method"]=="two_then_partners"}
    controls={(r["dataset"],r["role"]):r for r in prior if r["arm"]=="u20_device"}
    assert set(expected)==set(controls) and len(expected)==len(real)==4
    data={r["id"]:r for r in rows(["A","calibration"])}
    witnesses={}
    for path in previous:
        for r in readlines(path):
            if r["arm"]!="u20_device":continue
            assert r["id"] not in witnesses
            witnesses[r["id"]]=r
    assert len(data)==12221 and set(witnesses)==set(data)
    totals=defaultdict(Counter)
    visits=defaultdict(list)
    for path in paths:
        for r in readlines(path):
            old=witnesses.pop(r["id"])
            same(r,old,(*VISUAL,*EVIDENCE,"bank_bytes","prefix_n","suffix_n","saved_bytes","branch","action",
                        "bank_signature","checked_cells","prefix_maps_sha","merger_sha"))
            x=data[r["id"]]
            idx=x["dataset"],x["role"]
            k,j=len(r["checked_cells"]),len(r["partner_cells"])
            assert len(set(r["checked_cells"]+r["partner_cells"]))==k+j
            assert (not j and not r["fallback"]) or old["fallback"]
            a=cost(old,k,0)
            b=cost(r,k,j)
            assert r["pair_count"]==b
            totals[idx].update(images=1,previous_pairs=a,live_pairs=b,visits=k+j,
                        lower_pairs=int(b<a),same_pairs=int(b==a),extra_pairs=int(b>a),
                        extra_rows=max(0,b-a),saved_rows=max(0,a-b),
                        previous_fallback=int(old["fallback"]),live_fallback=int(r["fallback"]))
            visits[idx].append(k+j)
    assert not witnesses
    out=[]
    for r in real:
        idx=r["dataset"],r["role"]
        y=expected[idx]
        c=totals[idx]
        z=controls[idx]
        assert r["actual_upload"]==z["actual_upload"] and r["saved"]==z["saved"]
        assert r["images"]==y["images"]==z["images"]==c["images"]
        assert r["fallback"]==c["live_fallback"] and c["previous_fallback"]==z["fallback"]
        assert r["queries"]==c["visits"] and r["pairs"]==c["live_pairs"]
        assert r["full_pairs"]==y["full_pairs"] and r["sim_queries"]==y["queries"]
        assert r["prefix_exit"]==z["prefix_exit"]==y["prefix_exit"]
        assert c["saved_rows"]-c["extra_rows"]==c["previous_pairs"]-c["live_pairs"]
        v=visits[idx]
        out.append(dict(**r,u20_fallback=c["previous_fallback"],u20_pairs=c["previous_pairs"],
              sim_fallback=y["fallback"],sim_pairs=y["pairs"],lower_pairs=c["lower_pairs"],
              extra_pairs=c["extra_pairs"],same_pairs=c["same_pairs"],saved_pairs=c["saved_rows"],
              added=c["extra_rows"],mean_query=sum(v)/len(v),p95_query=float(np.percentile(v,95)),
              p99_query=float(np.percentile(v,99)),max_query=max(v),
              kept_pct=100*r["pairs"]/r["full_pairs"],relative_to_u20=100*r["pairs"]/c["previous_pairs"]))
    ex.add("routes",out)
    ex.end()


if __name__=="__main__":publish()

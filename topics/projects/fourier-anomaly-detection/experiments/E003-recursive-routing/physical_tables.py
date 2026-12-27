"""Export independently verified transfer and route totals. Never infer wall-clock effects."""
from __future__ import annotations
import sys
from control import E,get,put,sha
from study import info
from tables import output

MERGER=576*3584*2
MIDDLE=3*2304*1280*2


def publish(tag):
    root,f,_,_=info(tag)
    assert tag in ("R19","U09","U20","R23","R25")
    assert f["config"]["samples"]==["A","calibration"] and not f["config"]["audit"]
    details=get(root/"review.json")["details"]
    src=root/"arm_checks.json"
    assert sha(src)==details["arm_checks"]
    data=get(src)
    entries=data["records" if tag=="R19" else "totals"]
    for a in entries:
        count=a["images"]
        if tag=="U20":
            high=a["high"]
            assert 0<=high<=count
            assert a["pair_checked"]==a["pair_low"]+a["pair_high"]+a["fallback"]
            assert not a["full_middle_bytes"]%MIDDLE
            all_upload=a["full_middle_bytes"]//MIDDLE*(MERGER+MIDDLE)
            assert a["actual_upload"]+a["saved"]==all_upload
            a.update(total_saved_pct=100*a["saved"]/all_upload,
                     avg_library_h2d_bytes=a["actual_upload"]/count,avg_host_scan_min=a["host_scan_min"]/count,
                     avg_query_d2h_bytes=a["host_query"]/count,full_library_h2d=all_upload)
        if tag=="U09":
            assert a["saved_bytes"]==MIDDLE*a["saved"]
            a.update(middle_saved_pct=a["saved"]*100/a["total"],
                     total_saved_pct=100*a["saved_bytes"]/(a["total"]*(MERGER+MIDDLE)))
        if tag=="R25":
            a.update(nonmax_per_image=a["nonmax"]/count,split_per_image=a["split"]/count)
    assert sum(x["images"] for x in entries)==12221*(1 if tag=="U09" else len(f["config"]["arms"]))
    folder=E/"results"/tag;folder.mkdir(exist_ok=True)
    output(folder,"routes",entries)
    put(folder/"source.json",dict(run=root.name,source=sha(src),review=sha(root/"review.json"),
                                  table=sha(folder/"routes.csv"),arm_rows=details["arm_rows"]))
    print(tag,root.name,details["arm_rows"])


if __name__=="__main__":
    for item in sys.argv[1:]:publish(item)

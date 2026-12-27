"""D49. Per-request accounting across the three accepted U20 paths, without measuring time."""
from collections import Counter,defaultdict
import math
import os
from pathlib import Path
import sys
from arm_checks import same,EVIDENCE,VISUAL
from control import get,put,sha
from runio import product,rows
from study import info,check_stop
from tables import output
from paired import label
from verify_run import readlines

PREFIX,GPU,HOST=ARMS=["u20_prefix","u20_device","u20_host"]
PAIRS=3*2304*2304
MIDDLE=3*2304*1280*2
MERGER=576*3584*2
SHORT=3*8*1280*2
OUTPUT=["summary.json","totals.csv","strata.csv","products.csv"]


def config():
    return dict(name="D49",kind="analysis",program="suffix_cost.py",parents=["U20"],pred=["U20"],
                samples=["A","calibration"],decision="records/D49.md",outputs=OUTPUT,reserve_bytes=60000000,
                code=["arm_checks.py","tables.py","paired.py","test_suffix_cost.py","two_cell_router.py",
                      "two_cell_host.cpp","prefix_router.py"])


def calculate(a,r):
    assert a==r["arm"] and a in ARMS
    n=r["prefix_n"]+r["suffix_n"]
    assert r["prefix_n"]==8 and n in (12,32)
    early=r["signal_scope"]=="prefix"
    full=r["signal_scope"]=="full"
    assert r["signal_scope"] in ("prefix","pair","full")
    touched=(not early and a!=PREFIX)
    assert r["early_exit"]==bool(not full) and len(r["checked_cells"])==2*int(touched)
    assert full or a!=PREFIX or early
    assert r["fallback"]==bool(touched and full)
    assert not early or r["branch"]=="L"
    scan=touched and a==HOST
    upload=full or (touched and a==GPU)
    f=n*(MIDDLE+MERGER)
    s=(n-8)*MIDDLE
    assert r["suffix_uploaded"]==upload and r["saved_bytes"]==int(not upload)*s
    assert r["host_query_bytes"]==int(scan)*SHORT and r["host_scan_min"]==int(scan)*s
    assert r["bank_bytes"]==f-r["saved_bytes"]
    paired=(n-8)*3*8*2304
    gpu_pairs=(8+int(full)*(n-8))*PAIRS+(paired if touched and a==GPU else 0)
    cpu_pairs=paired*int(scan)
    gpu_rows=(8+int(upload)*(n-8))*3*2304
    cpu_rows=int(scan)*(n-8)*3*2304
    queried=r["bank_bytes"]+r["host_scan_min"]
    assert gpu_pairs+cpu_pairs==8*PAIRS+paired*int(touched)+int(full)*(n-8)*PAIRS
    assert queried==(gpu_rows+cpu_rows)*1280*2+n*MERGER
    return dict(images=1,prefix_exit=int(early),supplement=int(touched),full=int(full),fallback=int(r["fallback"]),
                total_bytes=f,suffix_bytes=s,h2d=r["bank_bytes"],scan_min=r["host_scan_min"],
                host_supply_min=queried,full_pairs=n*PAIRS,gpu_pairs=gpu_pairs,cpu_pairs=cpu_pairs,
                pairs=gpu_pairs+cpu_pairs,gpu_rows=gpu_rows,cpu_rows=cpu_rows,rows=gpu_rows+cpu_rows,
                query_d2h=r["host_query_bytes"],extra_pair_d2h=r["host_query_bytes"]+int(touched)*96*(1+(a==GPU)),
                index_h2d=64*int(touched))


def linked(group):
    x,y,z=(group[k] for k in ARMS)
    for other in (y,z):
        same(x,other,(*VISUAL,*EVIDENCE,"action","branch","prefix_maps_sha","merger_sha","prefix_n","suffix_n"))
        assert x["signals"]["upper"]==other["signals"]["upper"]
    same(y,z,("checked_cells",))
    values={a:calculate(a,group[a]) for a in ARMS}
    u,g,h=(values[k] for k in ARMS)
    assert u["prefix_exit"]==g["prefix_exit"]==h["prefix_exit"] and u["h2d"]==g["h2d"]
    excess=h["host_supply_min"]-g["h2d"]
    assert excess==h["fallback"]*h["suffix_bytes"]
    assert h["pairs"]-g["pairs"]==(h["fallback"]-g["fallback"])*(x["suffix_n"]*PAIRS)
    assert (h["rows"]-g["rows"])*1280*2==excess
    for a,r in values.items():
        r["extra_vs_device"]=r["host_supply_min"]-g["h2d"]
        r["fallback_mismatch"]=int(g["fallback"]!=h["fallback"])
    return values


def aggregate(ds,role,a,records):
    c=Counter()
    for r in records:c.update(r)
    n=c["images"]
    out=dict(dataset=ds,role=role,arm=a,**c,h2d_pct=c["h2d"]*100/c["total_bytes"],
             supply_pct=c["host_supply_min"]*100/c["total_bytes"],pairs_pct=c["pairs"]*100/c["full_pairs"])
    for key in ("h2d","host_supply_min","extra_vs_device","pairs","rows","extra_pair_d2h"):
        ordered=sorted(r[key] for r in records)
        for q in (50,95,100):
            out[key+"_p"+str(q)]=ordered[math.ceil(q*n/100)-1]
        out[key+"_avg"]=c[key]/n
    return out


def main(path):
    state=get(path)
    assert state["config"]==config() and os.environ["CUDA_VISIBLE_DEVICES"]==""
    root,f,receipt,files=info("U20")
    assert state["receipts"]=={"U20":receipt["receipt"]} and state["parents"]==[root.name]
    assert state["samples"]==f["samples"] and f["config"]["arms"]==ARMS
    for name in ("two_cell_router.py","two_cell_host.cpp","prefix_router.py"):
        assert state["code"][name]==f["code"][name]
    src=root/"arm_checks.json"
    assert sha(src)==get(root/"review.json")["details"]["arm_checks"]
    expected={(r["dataset"],r["role"],r["arm"]):r for r in get(src)["totals"]}
    assert len(expected)==12
    data={x["id"]:x for x in rows(["A","calibration"])}
    records=defaultdict(list); strata=defaultdict(Counter); products=defaultdict(Counter)
    for file in files:
        it=iter(readlines(file))
        for x in it:
            if len(data)%250==0:check_stop()
            sid=x["id"]
            item=data.pop(sid)
            group=dict(zip(ARMS,(x,next(it),next(it)),strict=True))
            assert x["role"]==item["role"] and x["sha256"]==item["sha256"] and x["id"]==item["id"]
            d=item["dataset"];g=item["role"];p=item["product"]
            size=label(item) if g=="A" else "calibration"
            assert x["prefix_n"]+x["suffix_n"]==(12 if product(item)=="MVTec/toothbrush" else 32)
            route=group[HOST]["signal_scope"]
            for arm,stats in linked(group).items():
                records[d,g,arm].append(stats)
                strata[d,g,size,x["branch"],route,arm].update(stats)
                products[d,p,g,arm].update(stats)
    assert not data and set(records)==set(expected)
    totals=[]
    for key,records0 in sorted(records.items()):
        total=aggregate(*key,records0)
        witness=expected[key]
        for k,m in dict(images="images",prefix_exit="prefix_exit",fallback="fallback",h2d="actual_upload",
                        full="full",scan_min="host_scan_min",query_d2h="host_query",supplement="pair_checked").items():
            assert total[k]==witness[m],(key,k,total[k],witness[m])
        totals.append(total)
    assert sum(x["images"] for x in totals)==3*12221
    dst=path.parent/"out"
    dst.mkdir()
    output(dst,"totals",totals)
    output(dst,"strata",(dict(dataset=d,role=g,size=s,branch=b,host_scope=h,arm=a,**r)
                          for (d,g,s,b,h,a),r in sorted(strata.items())))
    output(dst,"products",(dict(dataset=d,product=p,role=g,arm=a,**r) for (d,p,g,a),r in sorted(products.items())))
    put(dst/"summary.json",dict(checked=12221,source=root.name,receipt=receipt["receipt"],verified=sha(src),
        comparisons=len(totals)*8,definition="logical input bytes and query/reference pairs, no time attribution"))


if __name__=="__main__":main(Path(sys.argv[1]))

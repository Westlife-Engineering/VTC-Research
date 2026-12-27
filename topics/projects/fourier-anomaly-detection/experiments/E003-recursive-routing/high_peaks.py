"""Conditional counts of actual high-branch peak inclusion and labeled cells on A only."""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
import sys
from control import get,put
from runio import rows
from high_transfer import ARMS,PARENTS
from paired import label
from tables import output
from study import select_paths
from verify_run import readlines


def statistics(rec,witness,row):
    retained=set(row["selected"])
    d=dict(images=1,kept=len(retained),tied_a=int(witness["tied_a"]>0),tied_z=int(witness["tied_z"]>0))
    if row["arm"] in ARMS:
        d.update(tie_reorder=int(row["target_peaks"]!=row["actual_peaks"]),moved=row["moved"])
    defect=set(rec["target"][0]) if rec["label"] else set()
    if defect:
        d.update(defect_cells=len(defect),selected_defect=len(retained&defect),all_hit=int(defect<=retained),
                 any_hit=int(bool(retained&defect)))
        assert d["selected_defect"]==row["hit"]
    for name in ("a","z"):
        peaks=witness[name+"_peaks"]
        hit=set(peaks)&retained
        assert len(peaks)==len(set(peaks))==2
        d.update({name+"_excluded":2-len(hit),name+"_first_missing":int(peaks[0] not in retained),
                  name+"_second_missing":int(peaks[1] not in retained),name+"_lost_both":int(not hit)})
        if defect:
            d.update({name+"_defect":len(set(peaks)&defect),name+"_defect_retained":len(hit&defect)})
    return d


def main(path):
    state=get(path);cfg=state["config"]
    assert cfg["pred"]==["R26","G18"] and cfg["samples"]==["A","calibration"]
    data={s["id"]:s for s in rows(cfg["samples"])}
    methods=[*PARENTS.values(),*ARMS]
    observed=defaultdict(dict)
    for src in select_paths(cfg["pred"]):
        for x in readlines(src):
            sid=x["id"];arm=x["arm"]
            if arm not in methods:continue
            assert x["role"]==data[sid]["role"] and arm not in observed[sid]
            observed[sid][arm]=x
    assert set(observed)==set(data)
    groups=defaultdict(Counter);classes=defaultdict(Counter);high=0
    for sid,group in observed.items():
        assert set(group)==set(methods)
        rec=data[sid]
        witness=group[ARMS[0]]
        if witness["branch"]!="H":continue
        high+=1
        size="calibration" if rec["role"]=="calibration" else label(rec)
        for arm,x in group.items():
            assert x["branch"]=="H" and x["signals"]==witness["signals"] and x["maps_sha"]==witness["maps_sha"]
            if arm in ARMS:
                assert all(x[k]==witness[k] for k in ("z_peaks","a_peaks","tied_a","tied_z"))
            s=statistics(rec,witness,x)
            groups[rec["dataset"],size,arm].update(s)
            classes[rec["dataset"],rec["product"],size,arm].update(s)
    folder=path.parent/"out";folder.mkdir()
    assert high==sum(v["images"] for k,v in groups.items() if k[2]==ARMS[0])
    output(folder,"peaks",(dict(dataset=d,size=g,arm=a,**v) for (d,g,a),v in sorted(groups.items())))
    output(folder,"products",(dict(dataset=d,product=p,size=g,arm=a,**v) for (d,p,g,a),v in sorted(classes.items())))
    put(folder/"summary.json",dict(arms=methods,high=high,low=len(data)-high,rows=high*len(methods)))


if __name__=="__main__":
    main(Path(sys.argv[1]))

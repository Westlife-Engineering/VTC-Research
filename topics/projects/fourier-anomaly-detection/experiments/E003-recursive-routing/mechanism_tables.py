"""Compact mechanism studies with independent reconciliation to paired quality."""
from pathlib import Path
from tables import output,project,ci,expose,PAIR,LIMIT
from study import E,INDEX,sha,path_for,get
import csv
import json
import sys


def same(left,right):
    assert left==right or abs(left-right)<1e-10,(left,right)


def profiles(meta):
    quality={};pairs={}
    for tag in ("S06","S07"):
        path=path_for(tag,"out/summary.json")
        meta["parents"][tag]=sha(path)
        study=get(path)
        for row in study["quality"]:
            k=(row["dataset"],row["arm"])
            if k in quality:
                for m in LIMIT:
                    for key in ("point","lo","hi","valid"):
                        same(row[m][key],quality[k][m][key])
            quality[k]=row
        for row in study["pairs"]:
            if row["dataset"]!="equal":
                k=tuple(row[t] for t in PAIR)
                pairs[k]=row
    return quality,pairs


def match(summary,meta,folder):
    quality,pairs=profiles(meta)
    checks=0
    records=[]
    for r in summary["rows"]:
        ds,a,m=r["dataset"],r["gate"],r["endpoint"]
        q=quality[ds,a]
        assert q["denominator"][m]==r["images"] and q["numerator"][m]==r["actual_alarms"]
        same(q[m]["point"],r["actual_recalibrated"])
        comparison=next(x for x in summary["comparisons"] if x["gate"]==a)
        z=pairs[ds,a,comparison["ref"]]["fixed_threshold"][m]
        f=r["fixed"]
        for k,v in f["actual_minus_ref"].items():
            same(z[k],v)
        for i,j in [("within_class","class_mix"),("within_profile","profile_mix")]:
            same(f["matching"]["point"],f[i]["point"]+f[j]["point"])
        assert r["permuted_minus_actual"]["valid"]==2000
        checks+=1
        records.append(dict(**project(r,["dataset","gate","endpoint","images","groups",
                        "actual_alarms","actual_recalibrated"]),**ci(f,list(f)),
                        **{"permuted_"+k:v for k,v in r["permuted_minus_actual"].items()}))
    assert checks==len(summary["comparisons"])*2*3
    meta["verified"]=checks
    output(folder,"matched",records)



def gate_only(summary,meta,folder):
    assert summary["diagnostic_only"]
    audit=path_for("D08","out/audit.json")
    assert get(audit)["quality_checks"]==72
    meta.update(verified=72,audit=sha(audit))
    for fn in ("signals.csv","contrasts.csv"):
        source=path_for("D08","out/"+fn)
        assert get(audit)["outputs"][fn]==sha(source)
        (folder/fn).write_bytes(source.read_bytes())


def offsets(summary,meta,folder):
    _,pairs=profiles(meta)
    count=0
    totals=[]; split=[]
    for r in summary["comparisons"]:
        identifiers=project(r,[*PAIR,"mode","threshold","variant"])
        if r["mode"]=="raw" and r["variant"]=="real":
            q=pairs[tuple(r[k] for k in PAIR)]
            fixed=r["threshold"]=="fixed_parent"
            for endpoint in LIMIT:
                v=(q["fixed_threshold"] if fixed else q)[endpoint]
                for k,x in v.items():
                    same(r[endpoint][k],x)
                if not fixed:
                    values=r["transitions"][endpoint]
                    assert q["transitions"][endpoint]==dict(n=values["images"],rescued=values["rescued"],lost=values["lost"])
                count+=1
        extra={}
        for field,prefix in (("quantization_gap","quant_"),("gap_to_real","gap_")):
            if r[field]:
                extra.update({prefix+k:v for k,v in ci(r[field],LIMIT).items()})
        totals.append(dict(**identifiers,**ci(r,LIMIT),**extra,
                         **expose(r,"transitions",LIMIT),
                         **{"flip_"+k:v for k,v in expose(r,"quantization_flips",LIMIT).items()}))
        for branch,z in r["by_gate"].items():
            split.append(dict(**identifiers,branch=branch,**expose(dict(y=z),"y",LIMIT)))
    assert count==6*2*2*3
    meta["verified"]=count
    output(folder,"offsets",totals)
    output(folder,"by_gate",split)


def cross(summary,meta,folder):
    quality,pairs=profiles(meta)
    assert summary["diagnostic"] and sum(summary["verified_endpoints"].values())==72
    audit=path_for("C08","out/audit.json")
    assert any(r["sha256"]==meta["sha256"] for r in get(audit)["outputs"])
    detail=path_for("C08","out/details.json")
    extra=get(detail)
    meta["parents"]["C08_product"]=sha(detail)
    cuts=("gate_cut","ref_cut","cut_difference")
    output(folder,"thresholds",({**{k:v for k,v in q.items() if k not in cuts},
                               **{k:format(v,".17g") for k,v in ci(q,cuts).items()}} for q in extra["thresholds"]))
    totals=[]; changes=[]; omissions=[]
    for row in summary["rows"]:
        ids=project(row,["dataset","gate","reference","endpoint"])
        ds,a,b,m=ids.values()
        assert row["product"]=="ALL" and m in LIMIT
        z=pairs[ds,a,b]
        for kind,src in (("full",z[m]),("readout_first",z["fixed_threshold"][m])):
            for k,v in src.items():
                same(row["effects"][kind][k],v)
        for code,method in (("rr",b),("gg",a)):
            q=quality[ds,method]
            assert row["images"]==q["denominator"][m]
            assert row["alarms"][code]==q["numerator"][m]
            same(row["cells"][code]["point"],q[m]["point"])
        effects=row["effects"]
        same(effects["full"]["point"],effects["readout_mean"]["point"]+effects["threshold_mean"]["point"])
        t=z["transitions"][m]
        assert (t["n"],t["rescued"],t["lost"])==(row["images"],row["rescued"],row["lost"])
        totals.append(dict(**ids,**project(row,["images","groups","changed_groups","rescued","lost",
                         "rescued_same_set","lost_same_set"]),**row["alarms"],**ci(row["cells"],list(row["cells"])),
                           **ci(effects,list(effects)),**row["recalibration"]))
        for label,v in row["transitions"].items():
            changes.append(dict(**ids,transition=label,**v))
        terms=[z for z in extra["rows"] if project(z,ids)==ids]
        terms.sort(key=lambda term:term["product"])
        assert len(set(t["product"] for t in terms))==len(terms)==(12 if ds=="VisA" else 15)
        assert sum(v["images"] for v in terms)==row["images"]
        assert all(sum(v["alarms"][k] for v in terms)==q for k,q in row["alarms"].items())
        for v in terms:
            n=row["images"]-v["images"]
            assert n>0
            rr,gr,rg,gg=[100.*(row["alarms"][k]-v["alarms"][k])/n for k in ("rr","gr","rg","gg")]
            readout=(gr-rr+gg-rg)*.5
            threshold=(rg-rr+gg-gr)*.5
            same(readout+threshold,gg-rr)
            omissions.append(dict(**ids,without=v["product"],n=n,readout_mean=readout,
                                  threshold_mean=threshold,full=gg-rr))
    assert len(totals)==72 and len(changes)==5*72
    meta.update(verified=len(totals),audit=sha(audit))
    output(folder,"cells",totals)
    output(folder,"transitions",changes)
    assert len(omissions)==12*27*3
    output(folder,"drop_product",omissions)


def recheck(tag,meta,folder):
    refs={}
    total=0
    for filename in ("flow","flows_by_product","flows_by_action"):
        member="out/"+filename+".csv"
        old=path_for(tag[:-1],member)
        new=path_for(tag,member)
        meta["parents"][filename]=sha(old)
        meta["parents"][filename+"_new"]=sha(new)
        with old.open() as a,new.open() as b:
            for x,y in zip(csv.DictReader(a),csv.DictReader(b),strict=True):
                assert x==project(y,x)
                assert int(x["same_set_alarm_flip"])==int(y["same_set_rescued"])+int(y["same_set_lost"])
                total+=1
                if filename=="flow" and y["size"]!="calibration":
                    key=tuple(y[k] for k in (*PAIR,"size"))
                    assert key not in refs
                    refs[key]=y
    if tag=="I06x":
        src=path_for("C08","out/summary.json")
        meta["parents"]["C08"]=sha(src)
        count=0
        for row in get(src)["rows"]:
            ds,a,b,m=(row[t] for t in ("dataset","gate","reference","endpoint"))
            if not a.startswith("b6_"):
                continue
            sizes=dict(fpr=["normal"],recall=["tiny","other"],tiny_recall=["tiny"])[m]
            for t in ("rescued","lost"):
                for u,v in ((t,t),("same_set_"+t,t+"_same_set")):
                    assert sum(int(refs[ds,a,b,z][u]) for z in sizes)==row[v]
            count+=1
        assert count==24
        meta["cross_checks"]=count
    meta["verified"]=total
    names=[*PAIR,"size","images","set_change","rescued","lost","same_set_alarm_flip","same_set_rescued","same_set_lost"]
    output(folder,"directions",(project(r,names) for r in refs.values()))


def tail(summary,meta,folder):
    assert summary["verified_endpoints"]=={"C08":12,"S06":12}
    assert summary["diagnostic"] and summary["split"]=="A"
    base=path_for("C08","out/summary.json")
    detail=path_for("C11","out/details.json")
    meta["parents"].update(C08=sha(base),C11_product=sha(detail))
    records=[];overlap=[];changes=[];cuts=[]
    prior=get(base)["rows"]
    for r in summary["rows"]:
        ids=project(r,["dataset","gate","reference","endpoint"])
        z,=[p for p in prior if project(p,ids)==ids]
        assert all(r["alarms"][k]==v for k,v in z["alarms"].items())
        for k in ("rescued","lost","images","groups","rescued_same_set","lost_same_set"):
            assert r[k]==z[k]
        ids.update(replace=r["replace"])
        records.append(dict(**ids,images=r["images"],groups=r["groups"],**r["alarms"],
                       **ci(r["deltas"],list(r["deltas"])),**ci(r["support"],list(r["support"]))))
        for name,e in r["transitions"].items():
            changes.append(dict(**ids,transition=name,**project(e,["rescued","lost","changed_groups",
                                "rescued_same_set","lost_same_set"]),**ci(e,["rescued_draws","lost_draws"])))
        for name,e in r["overlap"].items():
            for direction,d in e.items():
                assert d["both"]["point"]+d["gate_only"]["point"]==r[direction]
                assert d["both"]["point"]+d["replacement_only"]["point"]==r["transitions"]["rr_to_"+name][direction]
                overlap.append(dict(**ids,bound=name,direction=direction,**ci(d,list(d))))
    for q in get(detail)["thresholds"]:
        cuts.append(dict(**project(q,["dataset","product","reference","replace","calibration",
                         "calibration_groups","branch_groups","missing","missing_draws","tie_gap","tie_gap_draws"]),
                         **{k:format(v,".17g") if isinstance(v,float) else v for k,v in q["point"].items()},
                         **{"full_"+k:v for k,v in q["full_tail_draws"].items()}))
    assert (len(cuts),len(records),len(overlap),len(changes))==(54,12,48,60)
    for k,table in (("deltas",records),("overlap",overlap),("thresholds",cuts),("transitions",changes)):
        output(folder,k,table)
    meta.update(verified=len(records),audit=sha(path_for("C11","out/audit.json")))


def publish(tag):
    fn=path_for(tag,"out/summary.json")
    cfg=get(INDEX/(tag+".json"))
    folder=E/"results"/tag
    folder.mkdir(exist_ok=True)
    meta=dict(source=cfg["run_id"],receipt=cfg["receipt"],sha256=sha(fn),parents={})
    if tag=="M07":
        match(get(fn),meta,folder)
    elif tag=="D08":
        gate_only(get(fn),meta,folder)
    elif tag=="G08":
        offsets(get(fn),meta,folder)
    elif tag=="C08":
        cross(get(fn),meta,folder)
    elif tag in ("I02x","I06x"):
        recheck(tag,meta,folder)
    elif tag=="C11":
        tail(get(fn),meta,folder)
    else:
        raise KeyError(tag)
    meta["tables"]={p.name:sha(p) for p in sorted(folder.glob("*.csv"))}
    (folder/"source.json").write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
    print(tag,meta["verified"],"verified records")


if __name__=="__main__":
    for name in sys.argv[1:]:
        publish(name)

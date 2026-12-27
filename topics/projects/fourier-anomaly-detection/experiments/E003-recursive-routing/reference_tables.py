"""Publish R03, R09 and R10 summaries. Read only checked, registered endpoint tables."""
from __future__ import annotations
from collections import Counter,defaultdict
import csv
import json
import sys
from study import E,INDEX,get,path_for,sha
from tables import LIMIT,output,project,ci,PAIR

DIRECT={"ag":"ag","merger":"merger-only"}
BINARY={"X_RO_2_FO":"L","X_OO_8_FO":"H"}
P="P61-160510"
M="merger-only"
SIZES=("normal","tiny","other")


class Export:
    def __init__(self,tag):
        self.base=E/"results"/tag
        self.base.mkdir(exist_ok=True)
        self.sources={}
        self.tables={}

    def source(self,tag,key):
        path=path_for(tag,"out/"+key)
        self.sources[tag+"/"+key]=dict(source=get(INDEX/(tag+".json"))["run_id"],sha256=sha(path))
        if key.endswith(".json"):
            return get(path)
        with path.open() as f:
            return list(csv.DictReader(f))

    def add(self,name,items):
        data=list(items)
        assert data
        output(self.base,name,data)
        self.tables[name+".csv"]=sha(self.base/(name+".csv"))

    def end(self):
        record=dict(sources=self.sources,tables=self.tables)
        (self.base/"source.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
        print(self.base.name,len(self.tables),"registered-source reports")


def summary(row):
    out=project(row,PAIR)
    for m in LIMIT:
        g=row["guard"][m]
        out.update({m+"_"+k:g[k] for k in ("point_pass","ci_pass","changed_groups","flags")})
        out.update({m+"_"+k:v for k,v in row["transitions"][m].items()})
        out[m+"_fixed"]=row["fixed_threshold"][m]["point"]
    out.update(ci(row,LIMIT))
    out.update(point_all=all(row["guard"][m]["point_pass"] for m in LIMIT),
               interval_all=all(row["guard"][m]["ci_pass"] and not row["guard"][m]["flags"] for m in LIMIT))
    return out


def flow_checks(ex,tag):
    current=ex.source(tag,"flow.csv")
    names=[*PAIR,"size","images","set_change","mean_displaced","score_change","alarm","ref_alarm","rescued","lost",
           "same_set_rescued","same_set_lost","fixed_alarm_flip","threshold_only_flip","threshold_canceled"]
    for v in current:
        assert int(v["same_set_alarm_flip"])==int(v["same_set_rescued"])+int(v["same_set_lost"])
    ex.add("flow",(project(r,names) for r in current))
    return current


def reduce_report():
    ex=Export("I03")
    ps=ex.source("S03","summary.json")
    bank=ex.source("D03","material.json")
    assert len(bank)==27
    rows=[]
    for a in sorted(next(iter(bank.values()))):
        parts=[v[a] for v in bank.values()]
        n=[len(x["indices"]) for x in parts]
        t=[x["tensor_bytes"] for x in parts]
        stats=sum(x["statistic_bytes"] for x in parts)
        known=sum(x["resident_bytes"] for x in parts)
        assert sum(t)+stats==known
        assert all(t[i]==size*576*3584*2+(4608 if a.startswith("merger_") else 0) for i,size in enumerate(n))
        rows.append(dict(arm=a,products=len(parts),minimum_n=min(n),maximum_n=max(n),sum_n=sum(n),min_tensor=min(t),
                    max_tensor=max(t),resident=known,tensors=sum(t),statistics=stats))
    assert len(rows)==26
    ex.add("storage",rows)
    primary=[]
    for v in ps["pairs"]:
        if v["dataset"]=="equal":
            continue
        a=v["candidate"];b=v["reference"]
        if b in (P,DIRECT[a.split("_")[0]]):
            primary.append(summary(v))
    ex.add("against_full_library",primary)
    risk=ex.source("I03","risk.csv")
    ex.add("saturation",({**r,"saturation_rate":100.*int(r["one"])/int(r["images"])}
                         for r in risk if r["product"]=="ALL"))
    flow_checks(ex,"I03")
    ex.end()


def block_report(tag):
    ex=Export(tag)
    s=ex.source(tag,"summary.json")
    fit=ex.source(tag,"fits.json")
    assert len(fit)==27 and s["anchor_checks"]==48884
    priors=ex.source(tag,"analysis.csv")
    groups=defaultdict(Counter)
    is_prefix=tag=="G09"
    keys=["dataset","role"]+(["method","cap"] if is_prefix else [])
    for r in priors:
        base=tuple(r[k] for k in keys)
        for size in (r["size"],"all"):
            groups[(*base,size)].update({k:int(v) for k,v in r.items() if k not in (*keys,"product","size")})
    rows=[]
    for key,v in sorted(groups.items()):
        row=dict(zip(keys+["size"],key,strict=True))
        if row["size"]=="all":
            expected={("MVTec","A"):865,("VisA","A"):1516,("MVTec","calibration"):2908,("VisA","calibration"):6932}
            assert v["images"]==expected[key[:2]]
        if is_prefix:
            assert v["loaded"]+v["saved"]==v["full"]
            more=v["images"]-v["complete"]-v["eligible"]
            assert more>=0 and v["high"]+v["eligible"]<=v["images"]
            row.update(exit_pct=100*v["eligible"]/v["images"],supplement_pct=100*more/v["images"],
                       bytes_saved=v["saved"]*s["per_image_tap_bytes"],saved_pct=100*v["saved"]/v["full"])
        else:
            assert v["cells"]==v["images"]*576 and 0<=v["roll_changed"]<=v["cells"]
            row.update(changed_pct=100*v["roll_changed"]/v["cells"])
        rows.append({**row,**v})
    if is_prefix:
        fitrows=[]
        for prod,desc in sorted(fit.items()):
            for arm,met in desc["arms"].items():
                assert set(met["refs"]).isdisjoint(met["source"])==met["held"]
                assert met["nfit"]==len(met["source"]) and met["taps_per_query"]==len(met["refs"])
                fitrows.append(dict(product=prod,arm=arm,original=desc["n"],
                                    **project(met,["nfit","taps_per_fit","taps_per_query","held","identity"])))
        assert len(fitrows)==27*12
        ex.add("fit_sizes",fitrows)
    ex.add("prefix" if is_prefix else "roll",rows)
    calls=defaultdict(Counter)
    for v in s["dispatch"]:
        b=v["branch"]
        assert b in ("L","H")
        calls[v["dataset"],v["role"],v["label"],v["arm"]][b]+=v["n"]
    ex.add("branches",(dict(dataset=d,role=r,size=z,arm=a,images=v["H"]+v["L"],high=v["H"],low=v["L"])
                       for (d,r,z,a),v in sorted(calls.items())))
    ex.end()


def gates(tag):
    ex=Export(tag)
    flow=flow_checks(ex,tag)
    actions=ex.source(tag,"flows_by_action.csv")
    counts=defaultdict(Counter)
    for row in actions:
        ref=row["reference"]
        if ref not in ("b6_m_bin","b6_p_bin","b6_s_bin"):
            continue
        key=tuple(row[k] for k in [*PAIR,"size"])
        event=BINARY[row["previous_action"]]+BINARY[row["action"]]
        counts[key][event]+=int(row["images"])
    out=[]
    for r in flow:
        k=tuple(r[j] for j in [*PAIR,"size"])
        if k not in counts:
            continue
        c=counts[k]
        assert sum(c.values())==int(r["images"])
        assert c["HL"]+c["LH"]>=int(r["set_change"])
        out.append(dict(**project(r,[*PAIR,"size","images","set_change","rescued","lost"]),
                        **{e:c[e] for e in ("LL","LH","HL","HH")}))
    ex.add("changes",out)
    ex.end()


if __name__=="__main__":
    for name in sys.argv[1:]:
        if name=="I03":
            reduce_report()
        elif name in ("G09","G10"):
            block_report(name)
        elif name in ("I09","I10"):
            gates(name)
        else:
            raise ValueError(name)

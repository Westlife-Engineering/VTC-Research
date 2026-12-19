"""Historical quality, original thresholds, branch populations and paired transitions."""
from collections import Counter

from common_eff import *
from gatecheck import checked
from signals import P24, P53, SHORT, LONG, POLICIES
from review import records

CANDIDATES = (LONG, SHORT, P53, P24)
BRANCHES = {m:(("low","high") if m==P24 else ("L","B","U")) for m in CANDIDATES}
POOLS = ("pool", *DS)
METRICS = ("micro","fp","tp","AUROC","AP")


def evidence():
    series = list(records(checked("observations.jsonl.gz")))
    tests = [r for r in series if r["split"]=="test"]
    assert len(tests)==4891 and len({r["id"] for r in tests})==4891
    assert all(r["arms"][LONG]["branch"]==r["arms"][SHORT]["branch"] for r in tests)
    return tests


def csv_out(folder,name,rows):
    rows = list(rows)
    assert rows and len(set(tuple(r) for r in rows))==1
    rows_csv(folder/(name+".csv"),rows)
    return rows


def paired_changes(section, method, reference):
    """Actions have their OWN calibration. For negatives, improvements are avoided alarms."""
    def block(group, correct):
        c = Counter((int(r["arms"][reference]["alarm"]==correct),
                     int(r["arms"][method]["alarm"]==correct)) for r in group)
        return dict(n=len(group), gain=c[0,1], loss=c[1,0], both_correct=c[1,1], both_wrong=c[0,0])
    out = dict(n=len(section), changed_actions=sum(r["arms"][method]["action"] != r["arms"][reference]["action"]
                                                  for r in section),
               changed_score=sum(r["arms"][method]["s"] != r["arms"][reference]["s"] for r in section))
    for k,subset in (("normal",[r for r in section if not r["gold"]]),
                     ("anomaly",[r for r in section if r["gold"]]),
                     ("micro",[r for r in section if r["micro"]])):
        out.update({k+"_"+j:v for j,v in block(subset,k!="normal").items()})
    assert out["n"]==out["normal_n"]+out["anomaly_n"]
    return out


def sources(folder,images):
    quality = {}
    for r in csv_rows(checked("quality.csv")):
        parsed = {k:(float(v) if k in ("AUROC","AP","max_abs_error") else v if k in
                     ("dataset","method","verified_fields") else int(v)) for k,v in r.items()}
        quality[parsed["method"],parsed["dataset"]] = parsed
    assert len(quality)==15
    csv_out(folder,"quality",quality.values())
    csv_out(folder,"calibration",csv_rows(checked("calibration.csv")))
    byid = {r["id"]:r for r in images}
    timed = [byid[s["id"]] for s in load(TIMER)["real"]["defect"]["timed"]]
    differences, transitions, frequency = [], [], []
    for method in CANDIDATES:
        for dataset in POOLS:
            base = [r for r in images if dataset=="pool" or r["product"].split("/")[0]==dataset]
            sample = [r for r in timed if dataset=="pool" or r["product"].split("/")[0]==dataset]
            for b in ("all", *BRANCHES[method]):
                def section(rows):
                    return [r for r in rows if b=="all" or r["arms"][method]["branch"]==b]
                group = section(base)
                batch = section(sample)
                cat = dict(method=method,dataset=dataset,branch=b)
                for action in ("all", *POLICIES[method]["actions"]):
                    def count(rows):
                        return sum(action=="all" or r["arms"][method]["action"]==action for r in rows)
                    x,y = count(group), count(batch)
                    if action!="all" and x+y==0:
                        continue
                    frequency.append(dict(**cat, action=action, test_n=x, test_total=len(base),
                        test_fraction=x/len(base), timed_n=y, timed_total=len(sample), timed_fraction=y/len(sample)))
                counterparts = ["D"] + ([PRIMARY] if method!=PRIMARY else [SHORT])
                for refarm in counterparts:
                    delta = paired_changes(group,method,refarm)
                    transitions.append(dict(**cat, reference=refarm, **delta))
                    if b=="all" and dataset!="pool":
                        current,baseline = quality[method,dataset],quality[refarm,dataset]
                        diff = {key:current[key]-baseline[key] for key in METRICS}
                        assert diff["micro"]==delta["micro_gain"]-delta["micro_loss"]
                        assert diff["fp"]==delta["normal_loss"]-delta["normal_gain"]
                        assert diff["tp"]==delta["anomaly_gain"]-delta["anomaly_loss"]
                        differences.append(dict(method=method,dataset=dataset,reference=refarm,**diff))
    csv_out(folder,"quality_delta",differences)
    csv_out(folder,"transitions",transitions)
    csv_out(folder,"frequency",frequency)
    return quality


def library(folder):
    """Offline costs observed in the original run versus costs of this replay."""
    banks=load(U/"assets.json")["banks"]
    products=load(checked("products.json"))
    clocks=load(U/"replay.json")["offline_cut_seconds"]
    rows=[]
    for product,b in sorted(banks.items()):
        d=products[product]
        sizes={k+"_bytes":v["bytes"] for k,v in b["fields"].items()}
        rows.append(dict(product=product, n=b["n"], archive_bytes=b["size"], archive_sha256=b["sha256"],
                         **sizes, **{"historical_"+k+"_s":v for k,v in b["historic_s"].items()},
                         normal_map_bytes=d["normal_bytes"], normal_map_sha256=d["normal_sha"],
                         historical_map_loo_cpu_s=d["loo_cpu_s"], historical_map_loo_s=d["loo_wall_s"],
                         replay_fit_s=d["fit_s"]))
    csv_out(folder,"banks",rows)
    usage=[]
    for method in ("D", *CANDIDATES):
        fields = [] if method=="D" else ["merger","layer8","layer16","layer24"]
        if method not in ("D",P24):
            fields.append("window3")
        pinned=sum(r[k+"_bytes"] for k in fields for r in rows)
        usage.append(dict(method=method, fields=" ".join(fields), host_tensor_bytes=pinned,
                          reference_gpu_persistent_bytes=0, cutoff_bytes=8*len(products),
                          replay_order_statistic_s=clocks[method], historical_arm_calibration_s="unknown"))
    csv_out(folder,"offline",usage)
    return rows


def pareto(folder,quality,speed):
    """No utility weights or post-hoc tolerances. Keep both directions for the two FP axes."""
    points={}
    for m in ("D", *CANDIDATES):
        vec = {d+"_"+k:quality[m,d][k] for d in DS
               for k in ("micro","fp","AP" if d=="KSDD2" else "AUROC")}
        points[m] = dict(speed=1. if m=="D" else speed.get(m), **vec)
    def dominates(a,b):
        signs=[(-1 if k.endswith("_fp") else 1)*(points[a][k]-points[b][k]) for k in points[a]]
        return min(signs)>=0 and max(signs)>0
    rows=[]
    for m,x in points.items():
        valid=x["speed"] is not None
        dominated=" ".join(a for a in points if valid and points[a]["speed"] is not None and dominates(a,m))
        q={k:v-points["D"][k] if v is not None else None for k,v in x.items()}
        z={k:v-points[PRIMARY][k] if v is not None else None for k,v in x.items()}
        rows.append(dict(method=m, **x, dominated_by=dominated, frontier=int(not dominated) if valid else None,
                         **{"vs_D_"+k:v for k,v in q.items()}, **{"vs_primary_"+k:v for k,v in z.items()}))
    return csv_out(folder,"quality_speed",rows)


if __name__=="__main__":
    folder=U/"draft"/run_id()
    folder.mkdir(parents=True)
    print(folder)
    sources(folder,evidence())
    b=library(folder)
    print("archive",sum(i["archive_bytes"] for i in b))

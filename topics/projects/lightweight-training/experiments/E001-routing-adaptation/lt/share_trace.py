"""K3 registered trace checks, including per-branch donor equality and independent K1 endpoints."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np

from .records import EXP, REGISTER, digest, labels, read
from .score_io import check, unique_keys, FIELDS

ARMS = ("DD","CC","CD","DC","OD")
EXTRA = ("DD_replay","CC_replay")


def open_run(name, files):
    d, = labels(name)
    r = read(REGISTER/(d.name+".json"))
    check(r["status"]=="passed" and r["label"]==name and r["action"]=="eval"
          and r["artifact_uri"]==str(d) and digest(d/"evidence.json")==r["evidence"][0]["sha256"],
          "missing registration")
    hashes = read(d/"evidence.json")
    for file in ("config.json","pred.jsonl",*files):
        check(hashes[file]["sha256"]==digest(d/file), "changed "+file)
    return d,read(d/"config.json")


def stream(path):
    with path.open() as src:
        for line in src:
            yield json.loads(line,object_pairs_hook=unique_keys)


def control(w,r):
    by = {}
    for part in range(2):
        d,c = open_run(f"K1-{w}-{r}-{part}",())
        for a in stream(d/"pred.jsonl"):
            route, arm = a["route"].split("__")
            check(route==r,"different K1 route")
            if arm not in ("dense","tail"):
                continue
            key = ("DD" if arm=="dense" else "CC",a["question_id"])
            check(key not in by, "repeated endpoint")
            by[key]=a
    check(len(by)==384*4*2, "K1 control count")
    return by


def audit_branches(records, arms):
    check(tuple(v["arm"] for v in records)==arms, "incomplete trajectory")
    by={v["arm"]:v for v in records}
    first=records[0]
    check(len(first["lengths"])==4 and 80<first["end"]<min(first["lengths"]), "suffix")
    output={}
    for arm,r in by.items():
        check(r["end"]==first["end"] and r["lengths"]==first["lengths"], "length mismatch")
        check(0<=r["mass_error"]<2e-6 and 0<=r["sum_error"]<2e-6, "roundoff")
        source=by[arm[1]*2]
        check(source["actual"]==r["actual"], "donor trace mismatch")
        if arm in ("DD","CC") or arm.endswith("_replay"):
            check(source["actual"]==r["native"] and r["logits"]==source["logits"], "self replay")
        data={}
        for k in ("actual","native"):
            z=r[k]
            check(len(bytes.fromhex(z["sha256"]))==32, "trajectory hash")
            x=np.array(z["by_field_layer"])
            check(x.shape==(4,28,4) and np.isfinite(x).all() and x.min()>=0 and x.max()<=1
                  and np.all(x[:,:,2:3]<=x[:,:,:2]+2e-6) and np.all(x[:,:,:2]<=x[:,:,3:4]+2e-6),
                  "head summaries")
            data[k]=x
        output[arm]=data
    return output


def collect(w,r,smoke):
    name = f"K3-smoke-{r}" if smoke else f"K3-{w}-{r}"
    d,c = open_run(name,("shares.jsonl",))
    arms = ARMS + (EXTRA if smoke else ())
    check(c["key_share"]==r and c["adapter"]=="k3_"+w and c["share_version"]=="share-v1"
          and c["routes"]==[r+"__"+a for a in arms] and c["micro_eval"]==4 and c["k"]==64,
          "K3 settings")
    rows=[]
    for path,h in c["manifests"].items():
        check(digest(path)==h, "manifest")
        rows.extend(stream(Path(path)))
    rows=rows[:c["stop"]]
    check(len(rows)==(8 if smoke else 384) and len({v["group_id"] for v in rows})==len(rows), "rows")
    prior=control(w,r)
    pred=stream(d/"pred.jsonl")
    raw=stream(d/"shares.jsonl")
    records=defaultdict(list)
    differences=defaultdict(list)
    errors=[]
    for row in rows:
        a=next(raw)
        check(a["questions"]==[row["questions"][f]["question_id"] for f in FIELDS]
              and a["view_id"]==row["view_id"] and a["columns"]==["mean","last","min","max"],
              "unmatched trace")
        traces=a["records"]
        values=audit_branches(traces,arms)
        for t in traces:
            arm=t["arm"]
            errors.append(max(t["mass_error"],t["sum_error"]))
            for i,f in enumerate(FIELDS):
                p=next(pred)
                key=(arm,a["questions"][i])
                check(p["question_id"]==key[1] and p["route"]==r+"__"+arm and p["length"]==t["lengths"][i]
                      and p["field"]==f and p["view_id"]==a["view_id"] and p["run_id"]==d.name, "alignment")
                if arm in ("DD","CC"):
                    ref=prior[key]
                    check(all(ref[k]==p[k] for k in ("view_id","support_view_ids","prompt_sha256",
                               "option_order","length","target","kq","kr")), "different endpoint")
                    differences[arm].append((ref["first_id"]!=p["first_id"],
                         float(np.max(np.abs(np.subtract(ref["logits"],p["logits"]))))))
                for k,x in values[arm].items():
                    records[arm,k,row["visibility"],f].append(x[i,:,:2])
    check(next(pred,None) is None and next(raw,None) is None, "extra traces or predictions")
    print(name, len(rows), "max_error",max(errors), "trace",digest(d/"shares.jsonl"))
    for arm,changes in differences.items():
        print(arm,len(changes),sum(v for v,_ in changes),max(v for _,v in changes))
    for (arm,metric,subset,field),points in sorted(records.items()):
        avg=np.mean(points,axis=0)
        for l,(share,last) in enumerate(avg):
            yield dict(label=name,run=d.name,train=w,route=r,arm=arm,trajectory=metric,
                       subset=subset,field=field,n=len(points),layer=l,mean=share,last=last)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    rows=[]
    for train in (("wide",) if args.smoke else ("wide","full")):
        for route in ("wide","div"):
            rows.extend(collect(train,route,args.smoke))
    if not args.smoke:
        # Keep only natural all-image and core trajectories for the visibility question.
        rows=[v for v in rows if v["trajectory"]=="actual" and v["arm"] in ("DD","CC") and v["field"]=="vis"]
        path=EXP/"results/key_share_trace.csv"
        if path.exists():
            with path.open() as f:
                check(list(csv.DictReader(f))==[{k:str(x) for k,x in r.items()} for r in rows],"changed table")
        else:
            with path.open("x") as f:
                out=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
                out.writeheader()
                out.writerows(rows)
        print(path,digest(path))


if __name__=="__main__":
    main()

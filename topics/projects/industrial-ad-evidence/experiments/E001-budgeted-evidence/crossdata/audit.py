"""V01. Existing role metadata only. No image, mask or prediction is loaded."""
import csv
import io
import json
import os
from pathlib import Path
import subprocess
from collections import Counter
from common import save,sha
from scorecard import table

ROOT=Path(os.environ["IED_EXP"]).parents[4]
FAD="ea3732f7b2be189f06b810ffdf6008bcfe5632db"
IVR="a387cf4028baafab2f3628a5e2b438a6919a00f6"
PROJECTS="topics/projects/"
TRANSFER=PROJECTS+"fourier-anomaly-detection/experiments/E002-signal-localization/results/transfer/"
QUALITY=PROJECTS+"industrial-visual-routing/experiments/E003-industrial-quality/results/splits.csv"
TRACK={}


def artifact(commit,name):
    path=commit+":"+name
    raw=subprocess.check_output(["git","show",path],cwd=ROOT)
    TRACK[path]=sha(raw)
    return raw


def checked(path,expected):
    raw=path.read_bytes()
    TRACK[str(path)]=sha(raw)
    assert sha(raw)==expected
    return raw


def reader(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf8"))))


def main():
    old=reader(artifact(IVR,QUALITY))
    ev=json.loads(artifact(FAD,TRANSFER+"evidence.json"))
    run=ev["run"]
    assert run=="20261226T140322Z-gpu39-8efdfe737bb344eab73aec00023fce2b"
    base=Path.home()/"vtc-runs/fourier-anomaly-detection/E002-signal-localization"/run
    proof=checked(base/"meta/support.csv",ev["receipts"]["meta/support.csv"])
    assert proof==artifact(FAD,TRANSFER+"support.csv")
    transfer=reader(proof)
    scan=json.loads(checked(base/"overlap/scan.json",ev["receipts"]["overlap/scan.json"]))
    inventory=checked(base/"overlap/images.jsonl",scan["files"]["images.jsonl"])
    visa=reader(checked(Path.home()/"vtc-assets/datasets/industrial/VisA/split_csv/1cls.csv",scan["visa_split"]))
    visa_by_path={"VisA/"+r["image"]:r for r in visa}
    assert len(visa_by_path)==len(visa)
    counts=Counter()
    seen=set()
    db={"VisA":("VisA","visa"),"MVTec-AD":("MVTec","ad")}
    for line in inventory.splitlines():
        r=json.loads(line)
        ds=r["db"]
        if ds not in db:
            continue
        path=r["path"]
        assert path not in seen
        seen.add(path)
        category=r["category"]
        role=r["split"]
        assert role in ("train","test")
        if ds=="VisA":
            key=visa_by_path[path]
            assert key["split"]==role and key["object"]==category and key["label"] in ("normal","anomaly")
            positive=int(key["label"]=="anomaly")
        else:
            dataset,cls,split,part,image=path.split("/")
            assert (dataset,cls,split)==(ds,category,role) and image.endswith(".png")
            positive=int(part!="good")
        counts[ds,category,role,positive]+=1
    assert set(visa_by_path)<=seen
    records=[]
    summary={}
    for ds,(origin,target) in db.items():
        cohort={r["category"]:r for r in transfer if r["db"]==target}
        assert {c for d,c,_,_ in counts if d==ds}==set(cohort)
        q=[x for x in old if x["source"]==origin and x["category"]!="all"]
        roles={(v["category"],v["split"]):v for v in q}
        assert len(roles)==len(q)
        for cls,m in cohort.items():
            def old_count(role,key):
                return int(roles[cls,role][key]) if (cls,role) in roles else 0
            dev=old_count("dev","images")
            cal=old_count("cal","images")
            isolated=old_count("quarantined","images")
            test0=counts[ds,cls,"test",0]
            test1=counts[ds,cls,"test",1]
            assert counts[ds,cls,"train",1]==old_count("dev","positive")==old_count("cal","positive")==0
            assert counts[ds,cls,"train",0]==dev+cal+isolated
            assert test0==old_count("test","normal") and test1==old_count("test","positive")
            assert m["fold"]=="C" and int(m["positive"])<=test1 and int(m["normal"])<=test0
            records.append(dict(dataset=ds,product=cls,prior_dev_normal=dev,prior_dev_positive=0,
                                prior_cal=cal,isolated=isolated,prior_test_normal=test0,prior_test_positive=test1,
                                transfer_fold=m["fold"],transfer_normal=int(m["normal"]),
                                transfer_positive=int(m["positive"]),eligible_dev_positive=0))
        part=[d for d in records if d["dataset"]==ds]
        summary[ds]={k:sum(d[k] for d in part) for k,v in part[0].items() if type(v)==int}
        summary[ds]["products"]=len(part)
        assert sum(v for (name,*_),v in counts.items() if name==ds)==scan["counts"][ds]
    table("roles.csv",records)
    save("summary.json",dict(datasets=summary,source=run,hashes=TRACK,rasters=0,
               decision="No development positives. No IDs exported or reassigned. No cross-domain inference."))
    print(summary)


if __name__=="__main__":
    main()

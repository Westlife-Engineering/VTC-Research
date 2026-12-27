"""DINO54a2. Compare calibration-invariant location changes across all support groups."""
import csv
import numpy as np
from common import parent_file,save
from blind.guard import require
from reexpand.sensitivity import avg,load,FIX
from scorecard import parents,read,table,metric,dump_metrics
from sealstage.rules import ARMS,FIT

EXTRA=("T_circle_half","changes","T_half512","R30_half512")
FIELDS=(*FIX,*EXTRA)
TARGETS=("T_half2048","R30_half2048","R30c_half2048","R30_half512","m14_half","pure","R30_cover2048")


def main():
    jobs=parents()[:8]
    require([read(j)["fold"] for j in jobs]==list(range(8)),"folds")
    require(all(read(j)["fit"]==FIT and read(j)["hashes"]==read(jobs[0])["hashes"] for j in jobs),"heads")
    rows=[r for j in jobs for r in load(j,FIELDS)]
    wide=[r for j in jobs for r in load(j,FIELDS,True)]
    macro=avg(rows,FIELDS,extremes=("R30_half2048","pure"))
    by=avg(wide,FIELDS,("arm","product"))
    vals={(r["arm"],r["fold"]):r for r in rows}
    diff=[]
    for k in ARMS:
        for fold in range(8):
            for arm,base in (("median","leave"),("six","leave"),("zero","leave"),("median","six"),("fused","six")):
                a,b=vals[k+"."+arm,fold],vals[k+"."+base,fold]
                for field in ("T_micro","T_fp","R30_micro","R30_fp","m14"):
                    require(a[field]==b[field],"head moved alarm")
                diff.append(dict(arm=k+"."+arm,ref=k+"."+base,fold=fold,**{f:a[f]-b[f] for f in TARGETS}))
    pooled=avg(diff,TARGETS,("arm","ref"),extremes=("R30_half2048","T_half2048","pure"))
    changed=[]
    for j in jobs:
        with parent_file(j,"checks.csv").open() as f:
            for v in csv.DictReader(f):
                changed.append(dict(fold=read(j)["fold"],**v))
    table("checks.csv",changed)
    table("folds.csv",rows)
    table("macro.csv",macro)
    table("products.csv",by)
    table("paired.csv",pooled)
    save("summary.json",dict(jobs=jobs,arms=len(vals)//8,
        changed_batched=sum(int(v["fused_different"]) for v in changed),
        max_prequant_difference=max(float(v["max_difference"]) for v in changed),
        note="All four positioning rules compare the same scores under T16 and R30. Six contains own-product synthetic training."))
    dump_metrics([metric("DINO54a2","six-dev",v["arm"],"R30_half2048",v["R30_half2048"],"items","macro.csv")
                  for v in macro if v["scope"]=="all"])


if __name__=="__main__":
    main()

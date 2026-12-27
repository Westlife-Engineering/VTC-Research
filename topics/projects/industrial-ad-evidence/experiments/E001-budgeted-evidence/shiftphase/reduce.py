"""Predeclared summaries. Inputs are aggregate rows with no GT identities."""
import csv
from collections import defaultdict
import numpy as np
from common import parent_file
from scorecard import table
from shiftphase.design import SHIFTS

def retention(job,signs):
    with parent_file(job,"retained.csv").open() as f:
        a=list(csv.DictReader(f))
    out=[]
    for name,indices in signs.items():
        if name in ("base","frame0"):
            continue
        for arm in ("Q","R","QR"):
            rows=[r for r in a if r["condition"]==arm and int(r["index"]) in indices]
            assert len(rows)==6*len(indices)
            out.append(dict(view=name,arm=arm,**{k:np.mean([float(r[k]) for r in rows])
                            for k in ("ref","query","normal","tiny")}))
    table("retained.csv",out)

FIELDS=("mode","view","arm","t","micro","fp","pure","half","gain","loss","flip","common_gain","common_loss",
        "region_recall","retained_both","miss_first","m14","m14_half","roc05","sigma_diff","sigma_norm","cut_abs",
        "fp_new","fp_lost","tiny_flip","pure_flip","threshold_net","vh_net","clipped","common_safe",
        "safe_gain","safe_loss","inner","inner_gain","inner_loss","touches","edge_changes")

def simple(whole,by,paired,rows):
    table("compact.csv",[{k:r[k] for k in FIELDS} for r in whole if r["t"]=="fit"])
    table("lock.csv",[{k:r[k] for k in FIELDS} for r in whole if r["t"]=="lock"])
    effects=[]
    for r in paired:
        if not (r["a"].endswith(".QR.fit") or (r["kind"]=="side" and r["a"].endswith(".QR.lock"))):
            continue
        effects.append({k:r[k] for k in ("kind","a","b",*(k+t for k in ("half","flip","pure","micro","fp",
                     "miss_first","overlap") for t in ("","_lo","_hi")))})
    table("effects.csv",effects)
    fields=("micro","fp","pure","half","gain","loss","flip","common_gain","common_loss","clipped","inner",
            "inner_gain","inner_loss","absolute_score","overlap")
    signed=defaultdict(list)
    for r in rows:
        signed[r["mode"],int(r["index"]),r["condition"],r["t"]].append(r)
    out=[]
    for (mode,j,arm,t),group in signed.items():
        assert len(group)==6
        kind,dy,dx=SHIFTS[j]
        out.append(dict(mode=mode,index=j,kind=kind,dy=dy,dx=dx,arm=arm,t=t,
                        **{k:sum(float(r[k]) for r in group) for k in fields}))
    table("signed.csv",out)
    byp=defaultdict(dict)
    for r in by:
        if r["t"]=="fit" and r["arm"] in ("base","QR"):
            byp[r["mode"],r["product"]][r["view"]]=r
    pd=[]
    for (mode,p),g in byp.items():
        for k in ("half","micro","fp","pure","flip","region_recall","miss_first","cut_abs"):
            pd.append(dict(mode=mode,product=p,key=k,**{a:b[k] for a,b in g.items()}))
    table("p.csv",pd)

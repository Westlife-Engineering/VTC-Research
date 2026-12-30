"""Diagnostic decision rules separating alarm, concrete-class ordering and geometric voting.

A score-policy row is never treated as generated text. These rules access no donor,
mask or opposite query at inference. Only the empirical correctness counters are paired.
"""
import argparse
from pathlib import Path
import numpy as np
from .inc_stats import read
from .inc_parent import emit
from .runlog import write_json
from .config import digest


def trial(native, vote, alarm, corner):
    out={k:native[k] for k in ("product","pair_id","camera","bin")}
    for question in ("type","location"):
        for s in ("V","N"):
            k=s+"_"+question
            if native.get(k,"")=="":
                continue
            if alarm=="actual":
                out[k]=int(native[k])
                continue
            if alarm=="own":
                # This uses the question's own constrained score over all its letters.
                event=float(native[k+"_gate"])>0
            elif alarm=="binary":
                if native[s+"_binary_pred"] not in ("Yes","No"):
                    out[k]=0
                    continue
                event=native[s+"_binary_pred"]=="Yes"
            elif alarm in ("10","5"):
                event=int(native[("hit" if s=="V" else "fp")+alarm])==1
            else:
                raise KeyError(alarm)
            if s=="N":
                out[k]=int(not event)
            else:
                evidence=vote if question=="location" and corner=="grid" else native
                out[k]=int(event and int(evidence[question+"_rank1"]))
    for s in ("N","V"):
        if s+"_location" in out and s+"_type" in out:
            out[s+"_joint"]=out[s+"_location"]*out[s+"_type"]
    return out


def evaluate(cases,direct,dest,arms,geo):
    vote=read(direct,[geo])[geo]
    table=read(cases,arms)
    assert set(table)==set(arms)
    summary=[]
    rows=[]
    for arm,by in table.items():
        assert set(by)==set(vote)
        for mode in ("actual","own","binary","10","5"):
            for loc in (("letters",) if mode=="actual" else ("letters","grid")):
                m=dict(arm=arm,gate=mode,location=loc)
                ctr=[trial(z,vote[pid],mode,loc) for pid,z in sorted(by.items())]
                rows.extend(dict(**z,**m) for z in ctr)
                for metric in ("N_type","V_type","N_location","V_location","N_joint","V_joint"):
                    usable=[z for z in ctr if metric in z]
                    pred=np.array([z[metric] for z in usable])
                    base=np.array([int(by[z["pair_id"]][metric]) for z in usable])
                    m[metric]=int(pred.sum())
                    m[metric+"_n"]=len(pred)
                    m[metric+"_gain"]=int((pred>base).sum())
                    m[metric+"_loss"]=int((pred<base).sum())
                summary.append(m)
    emit(dest/"main.csv",summary)
    emit(dest/"cases.csv",rows)
    write_json(dest/"audit.json",dict(geo=geo,arms=arms,scorer=digest(__file__),
        inputs={str(f):digest(f) for f in (cases,direct)},sha={f.name:digest(f) for f in dest.glob("*.csv")}))
    print(len(by),"pairs",len(summary),"diagnostic policies",geo)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",type=Path,required=True)
    p.add_argument("--direct",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--geo",default="qwen.h24.24")
    a=p.parse_args()
    evaluate(a.cases,a.direct,a.out,a.arms,a.geo)

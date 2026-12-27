"""A-only necessary point conditions, explicitly separate from the causal predictions."""
from __future__ import annotations

import csv
from fractions import Fraction
import json
from pathlib import Path

from control import lock
from detector_frontier import derived
import frontier as f


PARENT="r69_mad"
FIXED=("b109_short","b109_Lnormal","b109_Hnormal")
VARIABLE={"b109_H_short":"H","b109_L_short":"L"}


def load(score,effects):
    ev={}
    quality=f.source(ev,score,"quality")
    nums={(r["arm"],r["dataset"]):f.hit(r) for r in quality if r["dataset"] in f.DB}
    assert len(nums)==len(quality)
    endpoints={a:nums[a,"VisA"]+nums[a,"MVTec"] for a,d in nums}
    assert endpoints[PARENT]==(230,443,23,43,443,6)
    assert endpoints[f.P]==(228,447,20,44,439,5)
    assert endpoints[f.M]==(196,408,27,37,429,9)
    draws={}
    for r in derived(ev,effects,"shuffle_metrics"):
        if r["shuffle"]!="both":
            continue
        a="b109_"+r["direction"]
        j=3*f.DB.index(r["dataset"])+f.METRICS.index(r["metric"])
        assert int(r["n"])==f.DEN[j] and int(r["draws"])==999
        assert int(r["observed"])==endpoints[a][j]
        n=float(r["random_median"])
        assert n.is_integer() and 0<=n<=int(r["n"])
        assert j not in draws.setdefault(a,{})
        draws[a][j]=int(n)
        assert abs(float(r["benefit_median_pp"])-100*f.ORIENT[j]*(int(r["observed"])-n)/f.DEN[j])<2.e-5
    assert set(draws)==set(VARIABLE)
    return ev,endpoints,{k:tuple(v[j] for j in range(6)) for k,v in draws.items()}


def delta(x,y):
    return sum(Fraction(50*(x[j]-y[j]), f.DEN[j]) for j in (0,3))


def check(q,refs):
    out=[]
    viable=[]
    for a in (*VARIABLE,*FIXED):
        v=q[a]
        m=delta(v,q[f.M])
        r=dict(arm=a,vs_r69=f.guard(v,q[PARENT]),vs_p=f.guard(v,q[f.P]),vs_m=f.guard(v,q[f.M]),
               m_gain_pp=float(m),m_gain_ok=m>=2)
        ok=r["vs_r69"] and r["vs_p"]
        if a in VARIABLE:
            z="b109_"+VARIABLE[a]
            med=refs[a]
            r.update(vs_floor=f.guard(v,q[z+"lo"]),vs_ceil=f.guard(v,q[z+"hi"]),
                     vs_normal=f.guard(v,q[z+"normal"]),vs_shuffle=f.guard(v,med),
                     tiny_vs_shuffle=all(v[j]>med[j] for j in (0,3)))
            ok=ok and all(r[k] for k in ("vs_floor","vs_ceil","vs_shuffle","tiny_vs_shuffle"))
            if ok:
                viable.append(a)
        elif a==FIXED[0]:
            r["vs_viable_dynamic"]=all(f.guard(v,q[x]) for x in viable)
            ok=ok and r["vs_viable_dynamic"]
        r["own_points"]=ok
        r["system_quality_necessary"]=ok and r["vs_m"] and r["m_gain_ok"]
        out.append(r)
    return out


def publish(score="S109",effects="D109j"):
    ev,q,refs=load(score,effects)
    screen=check(q,refs)
    folder=f.BASE/(score+"_screen")
    folder.mkdir(exist_ok=True)
    path=folder/"points.csv"
    keys=list(dict.fromkeys(k for r in screen for k in r))
    with path.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=keys,lineterminator="\n")
        writer.writeheader()
        writer.writerows(screen)
    meta=dict(sources=ev,script=f.digest(Path(__file__)),table=f.digest(path),
              decision=f.digest(Path(__file__).parent/"records/R109-screen.md"),
              shuffle_median=refs,quality=q)
    (folder/"source.json").write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n")
    print(path.read_text())


if __name__=="__main__":
    with lock("timing",shared=True):
        publish()

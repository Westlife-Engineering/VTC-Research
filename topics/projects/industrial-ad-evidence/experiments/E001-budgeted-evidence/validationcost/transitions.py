"""DINO33d. Quantify mismatched actions without imputing counterfactual latencies."""
from collections import defaultdict
import csv
import numpy as np
from common import expired,save,parent_file
from scorecard import parents,table,read
from validationcost.compare import donor
from validationcost.project import P,HIGH,MODES,flags
from validationcost.law import ranklaw,plans

def state(d,arm,t):
    f,need,early,call=flags(d,arm,t[:,None])
    if arm.startswith("s"):
        return f.astype(int),f,call&False
    return np.where(need,3+f,np.where(early,1+call,0)),f,call

def main():
    proj,previous,*runs=parents()
    assert read(previous)["prior"]==proj
    check={(r["block"],r["rule"],r["arm"]):r for r in csv.DictReader(parent_file(previous,"summary.csv").open())}
    rows=[]
    for high,run in zip(HIGH,runs,strict=True):
        meta=read(run)
        logs=defaultdict(list)
        for z in csv.DictReader(parent_file(run,"all.csv").open()):
            logs[z["arm"],z["product"]].append(z)
        audit={r["arm"]:r for r in csv.DictReader(parent_file(run,"macro.csv").open())}
        for m in (8,32):
            block=str(m)+"x0"
            arms={f"d{high}."+v:f"d{high}.n{m}."+("rayTop" if v=="mix" else v) for v in MODES}
            arms.update({f"s{s}":f"s{s}.n{m}.tile" for s in (588,high)})
            for arm,key in arms.items():
                expired()
                ms=[];tmp=defaultdict(list)
                for p in P:
                    with np.load(parent_file(proj,p+"."+block+".npz")) as a:
                        d={k:a[k] for k in a.files}
                    rec=logs[key,p]
                    assert list(d["ids"])==[r["id"] for r in rec]
                    ms.extend([float(z[q]) for z in rec for q in ("forward","reverse")])
                    for rule,mask,n,r in plans(d["rest"]):
                        t,w=ranklaw(donor(d,arm,mask,n),n or 1,r)
                        st,flag,call=state(d,arm,t)
                        if rule=="T":
                            np.testing.assert_array_equal(flag[0],[int(v["alert"]) for v in rec])
                            np.testing.assert_array_equal(call[0],[int(v["called"]) for v in rec])
                            orig=st,flag,call
                        a,b,c=orig
                        tmp[rule].append(dict(changed=w@(st!=a).sum(1),alert_flip=w@(flag!=b).sum(1),
                            upgrade=w@(call&~c).sum(1),downgrade=w@(c&~call).sum(1),
                            calls=w@call.sum(1),fp=w@flag[:,~d["y"]].sum(1),
                            micro=w@flag[:,d["tiny"]].sum(1)))
                assert abs(np.mean(ms)-float(audit[key]["mean_ms"]))<1.e-10
                assert abs(np.percentile(ms,95)-float(audit[key]["p95_ms"]))<1.e-10
                for rule,vals in tmp.items():
                    z={k:sum(v[k] for v in vals) for k in vals[0]}
                    for k in ("calls","fp","micro"):
                        if k=="calls" and arm.startswith("s"): continue
                        assert abs(z[k]-float(check[block,rule,arm][k]))<1.e-10
                    rows.append(dict(card=high,block=block,arm=arm,rule=rule,uuid=meta["uuid"],
                        measured_T_mean_ms=np.mean(ms),measured_T_p95_ms=np.percentile(ms,95),**z))
    table("changes.csv",rows)
    save("summary.json",dict(source=proj,audit=runs,inputs=previous,
        boundary="T timings only from D29f4, PIL RGB to host alert and centers B1. No simulated times or human review.",
        state="stop negative / early-positive low / early-positive upgraded / required reject / required alert. Fixed always one view."))
if __name__=="__main__":
    main()

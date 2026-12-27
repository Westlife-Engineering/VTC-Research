"""DINO19d. Paired D13b service-time substitutions with the same image and timing pass."""
import csv

import numpy as np

from common import expired, parent_file, read_jsonl, save, sha
from flow.simulate import fifo, GAPS, RHO
from scorecard import parents, read, table

NAMES = {"low":"280b12","far":"280b12.784b12f.r15.need","mix":"280b12.mix196sample.complete.r15.need",
         "both":"280b12.mix196sample.complete.r15.all"}


def main():
    source,mechanism = parents()
    info = read(source)
    assert source in read(mechanism)["parents"] and info["source"]=="D13"
    job = info["parents"][0]
    events = read_jsonl(parent_file(job,"latency.jsonl"))
    served,called = {},{}
    for arm,key in NAMES.items():
        rows = [r for r in events if r["arm"]==key and r["phase"]!="warm"]
        assert sha(str([(r["id"],r["phase"]) for r in rows]).encode())==info["inputs"]
        served[arm] = np.asarray([r["ms"] for r in rows])
        called[arm] = np.asarray([r["called"] for r in rows],bool)
    assert not called["low"].any() and called["both"].all()
    low,high = served["low"],served["both"]
    far,mix = called["far"],called["mix"]
    r = {"far":served["far"],"far_keep_skip":np.where(far,high,served["far"]),
         "far_proxy":np.where(far,high,low),"mix_proxy":np.where(mix,high,low),"mix":served["mix"]}
    controls = {(x["arm"],x["mix"],x["block"],x["kind"],float(x["value"])):x
                for x in csv.DictReader(parent_file(source,"simulated.csv").open())}
    with np.load(parent_file(source,"orders.npz"),allow_pickle=False) as route:
        draws = {key:route[key].astype(int) for key in route.files}
    out,timing = [],[]
    errors = r["mix_proxy"]-r["mix"]
    for kind,chosen in (("skip",~mix),("upgrade",mix),("all",np.ones(len(mix),bool))):
        timing.append(dict(group=kind,n=chosen.sum(),mean_error=errors[chosen].mean(),
          mae=np.abs(errors[chosen]).mean(),p95_abs=np.percentile(np.abs(errors[chosen]),95)))
    for path,seq in draws.items():
        expired()
        scenario,block = path.split("_")
        for kind,values in (("gap",GAPS),("load",RHO)):
            for value in values:
                avg = {}
                for arm,v in r.items():
                    s = v[seq]
                    mean = s.mean(1)
                    gap = np.full(len(seq),value) if kind=="gap" else mean/value
                    w,t = fifo(s,gap)
                    d = dict(service=mean,interval=gap,wait=w.mean(1),response=t.mean(1),
                             p95=np.percentile(t,95,axis=1),late=(t>25).mean(1))
                    if arm in ("far","mix"):
                        ref = controls[("mix196" if arm=="mix" else arm),scenario,block,kind,value]
                        assert abs(d["p95"].mean()-float(ref["p95_response"]))<1.e-8
                    avg[arm] = d
                for arm,d in avg.items():
                    part = dict(mix=scenario,block=block,kind=kind,value=value,arm=arm,n=seq.shape[1],reps=len(seq),
                                called=(far if arm.startswith("far") else mix)[seq].mean(),
                                overloaded=(d["service"]>=d["interval"]).mean())
                    delta = d["p95"]-avg["far"]["p95"]
                    out.append(dict(**part,**{k:x.mean() for k,x in d.items()},
                              delta_p95=delta.mean(),lo=np.percentile(delta,5),hi=np.percentile(delta,95),
                              error_p95_vs_mix=d["p95"].mean()-avg["mix"]["p95"].mean()))
    table("swap.csv",out)
    table("proxy.csv",timing)
    save("summary.json",dict(source=source,mechanism=mechanism,raw=job,calls=int(far.sum()),new=int(mix.sum()),
         kept=int((mix&far).sum()),added=int((mix&~far).sum()),removed=int((~mix&far).sum()),passes=2,
         caveat="Service time stress test only. Different gate and score geometry. No quality assigned to the hybrid."))


if __name__=="__main__":
    main()

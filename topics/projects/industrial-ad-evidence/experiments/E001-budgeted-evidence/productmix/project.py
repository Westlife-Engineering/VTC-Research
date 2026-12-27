"""DINO27e2a. Export only fit observations and pooled fixed price quotes."""
import csv
import numpy as np
from common import parent_file,save,expired
from contrast.score import P
from frontier.live import ADAPTIVE
from productmix.policy import score
from scorecard import parents,read,table


def extract(meta,keys):
    d,a=meta["direct"],meta["adaptive"]
    # Do not pass item or product names to the chooser.
    fit=dict(views=d["fit"],teacher=[[z["first"],z["high"]] for z in a["train"]])
    assert set(keys)==set(d["cut"])
    assert np.shape(fit["teacher"])==(16,2)
    assert all(np.shape(x)[0]==16 for x in fit["views"].values())
    z=score(fit,np.arange(16),keys)
    assert z.shape==(16,len(keys)+1)
    np.testing.assert_allclose(z.max(0),[a["cut"]["mean.bound"],*[d["cut"][k] for k in keys]],atol=1e-8,rtol=0)
    return fit


def main():
    records=[]; panels=[]
    jobs=parents()
    assert len(jobs)==8
    for i,(audit,clock) in enumerate(zip(jobs[:4],jobs[4:],strict=True)):
        expired()
        cfg=read(audit)
        assert cfg["run"]==clock
        keys=sorted(k for k in cfg["arms"] if k not in ADAPTIVE)
        with parent_file(audit,"macro.csv").open() as f:
            prices={r["arm"]:float(r["mean_ms"]) for r in csv.DictReader(f) if r["arm"] in keys}
        assert set(prices)==set(keys)
        records.extend(dict(slot=i,arm=k,mean_ms=prices[k]) for k in keys)
        train=[extract(read(clock,p+".json"),keys) for p in P]
        panels.append(dict(keys=keys,prices=[prices[k] for k in keys],train=train))
    save("anonymous.json",panels)
    table("prices.csv",records)
    save("summary.json",dict(ids=jobs,size=16,source="timing setup fits and global fixed mean_ms only",
         description="anonymous.json omits dev IDs, labels, per-item or per-product timing and output metrics."))


if __name__=="__main__":
    main()

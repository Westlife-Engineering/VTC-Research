"""Independent checks against previously archived D43 and D59 measurements."""
import numpy as np
from common import parent_file
from contrast.score import P
from lattice.keyscore import FIELDS as PRIOR_FIELDS,HEADS
from nativerange.events import RULES,OUTCOMES
from productmix.upper import load_csv
from scorecard import read


def regression(jobs,arms):
    root=read(jobs[0])
    d43=read(root["old"])["d43"][0]
    join=read(root["job"],"config.json")["parent_run_ids"][0]
    previous=read(join)["jobs"]
    count=0
    data={(v["arm"],v["product"]):v for v in load_csv(d43,"by")}
    for src in jobs:
        cfg=read(src)
        name=cfg["name"]
        route=read(cfg["job"])["route"]
        offset=0
        for p in P:
            n=len(read(src,p+".json")["ids"])
            items=arms[name]["raw"][:,:,offset:offset+n]
            old=data[route,p]
            for j,rule in enumerate(RULES):
                pref="T" if rule=="T16" else rule
                for stat,suffix in (("half","half2048"),("micro","micro"),("tp","tp"),("fp","fp"),("pure",None)):
                    key=pref+"_"+suffix if suffix else stat
                    np.testing.assert_allclose(items[0,j,:,OUTCOMES.index(stat)].sum(),float(old[key]),atol=1e-9,rtol=0)
                    count+=1
            if name!="phase":
                with np.load(parent_file(previous[int(name=="mean")],p+".npz")) as f:
                    k="compressed" if name=="mean" else name
                    z=f[k][:,HEADS.index("VH")]
                prior=np.concatenate([z[:1],z[99:148]])
                for key in ("micro","half","pure","fp","tp","m14","m14_half","cover","half512","twocircle"):
                    new="circle" if key=="twocircle" else key
                    np.testing.assert_allclose(items[:,0,:,OUTCOMES.index(new)],prior[:,:,PRIOR_FIELDS.index(key)],rtol=0,atol=1.e-12)
            offset+=n
        assert offset==506
    return dict(d43=d43,rows=count,d59b=previous)

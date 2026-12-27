"""D41c. Replay the T16 rule on first eight refs, verify D39d live report digests."""
import csv
import numpy as np
from common import expired, parent_file, save, sha
from contrast.score import P
from depthshift.policy import outcomes, STATIC
from depthshift.score import trials
from reservoir.guard import DIST
from reviewpath.cpu import Review
from scorecard import parents, table

ARMS={"small":"fixed588","mid":"fixed11","mix":"mixed","full11":"high11",
      "far11":"far11","display11":"axis11","union11":"either11"}


def main():
    source,live=parents()[:2]
    with parent_file(live,"all.csv").open() as f:
        rows=list(csv.DictReader(f))
    lookup={(r["arm"],r["product"],r["id"]):r for r in rows if r["arm"] in ARMS.values()}
    assert len(lookup)==len(ARMS)*506
    engine=Review()
    summary=[]
    for p in P:
        expired()
        data=trials(source,p,"8x0")
        n=len(data["y"])
        cache={}
        for arm,name in ARMS.items():
            out=outcomes(data,arm,"T")
            flags=out["flag"][0]
            paid=out["paid"][0]
            must=out["call"][0]&~paid
            for i,uid in enumerate(data["queries"][16:16+n]):
                r=lookup.pop((name,p,uid))
                values=(data["y"][i],data["tiny"][i],flags[i],out["call"][0,i],paid[i],must[i],out["early"][0,i])
                assert values==tuple(bool(int(r[k])) for k in ("positive","tiny","alert","called","paid","required","early"))
                digest=""
                coverage=0.
                if flags[i]:
                    j=STATIC.get(arm,3 if paid[i] else 1 if must[i] else 0)
                    key=i,j
                    if key not in cache:
                        mode="axis" if data["dist"][i,j]>DIST else "circle"
                        ids=engine(data["sites"][i,j],(300,840,840,840,630)[j],mode,2048)
                        assert len(np.unique(ids))==2048
                        cache[key]=sha(ids.tobytes())
                    digest=cache[key]
                    coverage=data["values"][i,j,1,2]
                assert digest==r["digest"] and coverage==float(r["cover2048"])
            summary.append(dict(product=p,arm=arm,n=n,paid=int(paid.sum()),digests=int(flags.sum())))
    assert not lookup
    table("by.csv",summary)
    save("summary.json",dict(source=source,live=live,arms=ARMS,checked=sum(r["n"] for r in summary),
        digests=sum(r["digests"] for r in summary),mismatches=0))


if __name__=="__main__":
    main()

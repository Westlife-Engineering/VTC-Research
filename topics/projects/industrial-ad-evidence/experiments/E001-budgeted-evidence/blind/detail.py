"""Follow through the loose screen on the exact Q6a tickets. No label access."""
import numpy as np
from common import expired,save
from roles.data import load_rgb
from scorecard import parents,table
from blind.guard import parent,fetch,check_panel,require,SIZES,PHASES
from blind.export import distance,pooled,verify_pair,LOOSE


def main():
    source = parents()[0]
    chain = parent(source,"Q6a-screen")
    panel = fetch(chain,"panel.json")
    check_panel(panel)
    routes = fetch(chain,"private/routes.json")
    ids,roles,batches = [],[],[]
    z = []
    for index,batch in enumerate(panel):
        for j,t in enumerate(batch["items"]):
            expired()
            ids.append(t)
            roles.append(PHASES[np.searchsorted(np.cumsum(SIZES),j,side="right")])
            batches.append(index)
            z.append(pooled(np.asarray(load_rgb(routes[t]))))
    z = np.stack(z)
    lower = np.minimum(distance(z),distance(z-z.mean((1,2),keepdims=True)))
    i,j = np.where(np.triu(lower<=LOOSE,1))
    require(len(i)==19,"loose screen changed")
    out = []
    for u,v in zip(i.tolist(),j.tolist(),strict=True):
        raw,centered = verify_pair(routes[ids[u]],routes[ids[v]])
        require(batches[u]==batches[v] and min(raw,centered)+1.e-7>=lower[u,v],"screen inconsistency")
        out.append(dict(first=roles[u],second=roles[v],lower=lower[u,v],raw=raw,centered=centered,
                        below_three=int(min(raw,centered)<=LOOSE)))
    table("loose.csv",sorted(out,key=lambda r:r["lower"]))
    save("summary.json",dict(source=source,candidates=len(out),full_3=sum(r["below_three"] for r in out),
         across_roles=sum(r["first"]!=r["second"] for r in out)))


if __name__=="__main__":
    main()

"""PE04. Post hoc same-model lead. No tuning or dropping low denominators."""
import numpy as np
from normalside.transfer import load,C,compare,ASSIGN
from normalside.audit import rho
from scorecard import parents,read,table
from common import save


def main():
    uid, = parents()
    tid, = read(uid)["inputs"]
    pilot = read(tid)["inputs"][0]
    mat = {(r["target"],r["source"]):r for r in load(pilot,"matrix") if r["kind"]=="spot"}
    audit = {r["model"]:r for r in load(uid,"audit")}
    rows,notes = [],[]
    for model in ("3B","7B"):
        g = {r["category"]:r for r in load(tid,"products") if r["model"]==model}
        y = np.array([float(g[c]["delta"])/float(g[c]["full"]) for c in C])
        for suffix in ("","_0","_1"):
            def array(k):
                return np.array([[float(mat[c,s][k+suffix]) for c,s in zip(C,a,strict=True)] for a in ASSIGN])
            d,n = array("delta"),array("full")
            assert n.min()>0
            x = d/n
            other = (3*d.mean(0)-d[0])/(3*n.mean(0)-n[0])
            vals = rho(x,y)
            if not suffix:
                assert np.isclose(vals[0],float(audit[model]["relative"]))
                for i,c in enumerate(C):
                    notes.append(dict(model=model,category=c,probe=n[0,i],probe_change=x[0,i],
                                other_change=other[i],real=g[c]["full"],real_change=y[i],
                                rho_omit=rho(np.delete(x[0],i),np.delete(y,i))))
            for k,v in (("same",x[0]),("others",other)):
                rows.append(dict(model=model,phase=suffix[-1:] or "both",source=k,min_full_all=n.min(),
                    **compare(v,y),ge=sum(vals>=rho(v,y)-1e-9)))
    table("fraction.csv",rows)
    table("ratio_products.csv",notes)
    save("summary.json",dict(inputs=[uid],n=6,assignments=len(ASSIGN)))


if __name__=="__main__":
    main()

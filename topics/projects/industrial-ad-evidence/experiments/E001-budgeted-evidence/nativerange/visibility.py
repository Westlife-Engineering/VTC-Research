"""D53c. G02 is a paired diagnostic, excluded from production quality and timing."""
from contextlib import ExitStack
import numpy as np
from common import parent_file
from contrast.score import P
from evidence.verify import groups
from nativerange.live import paths
from productmix.upper import load_csv
from scorecard import table


def check(cfg,plans):
    routes=paths(cfg["sources"])
    assert [r.name for r in routes]==cfg["keys"]
    regs=[{(r["product"],r["arm"]):r for r in load_csv(job,"by")} for job in cfg["d43"]]
    fields=("pairs","win","tie","loss","both","visible_only","hidden_only","neither")
    tally=np.zeros((8,len(routes),len(fields)))
    for p in P:
        rows,h,g,_=groups(p)
        with ExitStack() as stack:
            def open_one(job):
                return stack.enter_context(np.load(parent_file(job,p+".npz")))
            old=[open_one(job) for job in cfg["d43"]]
            native={job:open_one(job) for job in cfg["sources"][:5]}
            for i,(r,source) in enumerate(routes.items()):
                for fold in range(8):
                    s=old[fold][r.name+".s"] if r.side==784 else native[source][f"f{fold}.{r.name}.s"]
                    assert len(s)==len(rows)+len(h)+56
                    x=s[g["ix"]];y=s[len(rows):len(rows)+len(h)]
                    cut=s[:16].max()
                    a=x>cut;b=y>cut
                    values=(len(x),(x>y).sum(),(x==y).sum(),(x<y).sum(),
                            (a&b).sum(),(a&~b).sum(),(~a&b).sum(),(~a&~b).sum())
                    assert sum(values[1:4])==sum(values[4:])==len(h)
                    if (p,r.name) in regs[fold]:
                        v=regs[fold][p,r.name]
                        assert tuple(int(v[k]) for k in ("visible","win","tie"))==values[:3]
                    tally[fold,i]+=values
    records=[]
    for k,mix in plans.items():
        z=np.einsum("fij,i->fj",tally,np.array(mix))
        for label,part in (("original",z[:1]),("all",z),("others",z[1:])):
            records.append(dict(name=k,scope=label,**dict(zip(fields,part.mean(0)))))
    table("visibility.csv",records)

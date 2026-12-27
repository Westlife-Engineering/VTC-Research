"""DINO76. Developer-only sources ordered by the registered D43a identity list."""
from common import product_rows
from reservoir.distances import extension
from shiftphase.design import sources
from scorecard import read

RULES={"A":"aligned","P":"pair","C":"context","F":"freq","S":"spread","D":"donor"}
CACHED=("P","C","S")
ARMS=("AA",)+tuple(code for x in "PCFSD" for code in (x+x,x+"A","A"+x))

def data(first,pool,p):
    main,ref=sources(first)[p]
    hidden=product_rows(p,"visibility",roles=("hidden",))["hidden"]
    seq=main+hidden
    group=ref+extension(pool,p)
    ids=lambda rows:[r["id"] for r in rows]
    assert read(first,p+".json")==dict(ids=ids(seq),refs=ids(group[:8]),rest=ids(group[8:]))
    for key in ("id","group","file_sha256"):
        assert len({r[key] for r in seq+group})==len(seq)+64
    return main,hidden,group

def split(main,hidden,group,fold,job,p):
    k=8*fold
    refs=group[k:k+8]
    rest=group[:k]+group[k+8:]
    ids=lambda rows:[r["id"] for r in rows]
    meta=dict(ids=ids(main+hidden),refs=ids(refs),rest=ids(rest))
    assert read(job,p+".json")==meta
    return refs,main+hidden+[dict(r,role="donors") for r in rest],meta

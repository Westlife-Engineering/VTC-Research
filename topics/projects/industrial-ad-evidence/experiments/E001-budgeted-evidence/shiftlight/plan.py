"""D45a/b. Separate the support of the spatial bottleneck from its cardinality."""
from reexpand.stage import Route

PLAN={"588":Route(588,12),"672":Route(672,12),"b11":Route(784,11),"b12":Route(784,12)}
for k in (98,392):
    for mode in ("live","locked","reverse"):
        PLAN[f"{mode}{k}"]=Route(784,12,3,12,k)
PLAN["mean392"]=Route(784,12,3,12,392,"mean")


def regular(rows):
    base={r["group"]:i for i,r in enumerate(rows) if r["source_lighting"]=="regular"}
    return [i if i<16 else base[r["group"]] for i,r in enumerate(rows)]

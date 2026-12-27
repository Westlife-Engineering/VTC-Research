"""Compact D89 excerpts. Product paths, cell axes, and branch records remain registered."""
from collections import Counter, defaultdict
from reference_tables import Export


def main():
    out = Export("D89")
    out.source("D89","summary.json")
    axes = out.source("D89","axes.csv")
    out.add("bands",(r for r in axes if r["axis"]=="band" and r["product"]=="ALL"))
    out.add("products",(r for r in axes if r["axis"]=="band" and r["product"]!="ALL"
                        and r["index"] in ("top2","bottom2") and r["size"]=="all"))
    out.add("flows",(r for r in out.source("D89","flows.csv") if r["product"]=="ALL"))
    fields = ("dataset","product","role","size","candidate","reference","event","region")
    measures = ("images","set_change","displaced","lag_sum","immediate","immediate_displaced",
                "on_mask","rescued","lost","fixed_rescued","fixed_lost")
    totals = defaultdict(Counter)
    for r in out.source("D89","paths.csv"):
        if r["product"] != "ALL":
            continue
        key = tuple(r[k] for k in fields)
        c = totals[key]
        for k in measures:
            c[k] += int(r[k])
        step, n = int(r["step"]), int(r["images"])
        assert 1<=step<=192
        c["step_sum"] += step*n
        c["initial"] += (step == 1)*n
        c["first_half"] += (step <= 96)*n
    out.add("paths",(dict(**dict(zip(fields,k)),**v) for k,v in sorted(totals.items())))
    out.end()


if __name__ == "__main__":
    main()

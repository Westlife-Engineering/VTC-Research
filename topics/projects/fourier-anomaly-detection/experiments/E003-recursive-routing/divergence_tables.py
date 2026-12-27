"""Compact R83 effects from the independently verified track sums and integer histograms."""
from collections import Counter, defaultdict
import math
from reference_tables import Export
from study import E, get, sha, info


COLS=("dataset","product","role","size","mode","corner")
HIST=("first","single","continuous","peak","delay","rank","changes","outside")
NAMES=("early","late","identical","second","nonsecond")


def ratio(x,y):
    return x/y if y else None


def outcome(c):
    n,m,z=c["images"],c["diverged"],c["rejoined"]
    assert 0<=z<=m<=n and c["still_changed"]==m-z and c["same_final"]==n-m+z
    assert c["second"]<=m and c["tied"]<=m and c["immediate"]<=z
    assert c["common_lost"]+c["extra_lost"]==c["single"]
    assert c["common_lost"]+c["further_lost"]==c["continuous"]
    return dict(**c,first_step=ratio(c["first"],m),second_rate=ratio(c["second"],m),
           rejoin_rate=ratio(z,m),immediate_rate=ratio(c["immediate"],m),rank_mean=ratio(c["rank"],m),
           rejoin_delay=ratio(c["delay"],z),single_mean=ratio(c["single"],m),
           continuous_mean=ratio(c["continuous"],m),single_over_continuous=ratio(c["single"],c["continuous"]),
           common_over_continuous=ratio(c["common_lost"],c["continuous"]),
           changed_pick_rate=ratio(c["changes"],c["opportunities"]),
           outside_rate=ratio(c["outside"],c["changes"]),score_abs_mean=ratio(c["score_abs"],m),
           continuous_score_abs_mean=ratio(c["continuous_abs"],m))


def quantile(hist,part):
    n=sum(hist.values())
    target=math.ceil(part*n)
    total=0
    for step,count in sorted(hist.items()):
        total+=count
        if target and total>=target:
            return step
    return None


def numerics(v,c):
    row=dict(outcome(c))
    for k in HIST:
        hist=Counter({int(x):n for x,n in v.get(k,{}).items()})
        assert sum(x*n for x,n in hist.items())==c[k]
        if k=="first":
            assert hist.get(0,0)==c["images"]-c["diverged"]
            hist.pop(0,None)
        elif k not in ("rank","delay"):
            hist[0]-=c["images"]-c["diverged"]
        expected=c["rejoined"] if k=="delay" else c["diverged"]
        assert sum(hist.values())==expected and all(n>=0 for n in hist.values())
        row.update({k+"_median":quantile(hist,.5),k+"_p95":quantile(hist,.95),k+"_n":expected})
    return row


def main():
    out=Export("R83")
    root,_,_,_=info("R83")
    p=root/"arm_checks.json"
    review=root/"review.json"
    c=get(review)["details"]
    assert sha(p)==c["arm_checks"] and not c["interference"]
    out.sources["R83/arm_checks.json"]=dict(source=root.name,review=sha(review),sha256=sha(p),
                                          generator=sha(E/"divergence_tables.py"))
    d=get(p)
    assert d["images"]==12221 and d["low"]==9299 and d["repeated"]==288
    pooled=defaultdict(Counter)
    group=defaultdict(Counter)
    for r in d["strata"]:
        value=Counter({k:v for k,v in r.items() if k not in COLS})
        keys=(r["dataset"],r["role"],r["mode"],r["corner"])
        pooled[keys].update(value)
        for prod,z in [(r["product"],"all"),("ALL",r["size"])]:
            group[keys+(prod,z)].update(value)
    assert sum(c["images"] for c in pooled.values())==4*d["low"]
    hist=defaultdict(dict)
    for r in d["distribution"]:
        key=r["dataset"],r["role"],r["mode"],r["corner"]
        assert r["kind"] not in hist[key] and r["kind"] in HIST+NAMES
        hist[key][r["kind"]]=r["values"]
    assert hist.keys()==pooled.keys()
    overall,segments,parts=[],[],[]
    for key,c in sorted(pooled.items()):
        head=dict(zip(("dataset","role","mode","corner"),key))
        table=hist[key]
        overall.append(dict(**head,**numerics(table,c)))
        for names in (NAMES[:3],NAMES[3:]):
            assert sum(table.get(k,{}).get("images",0) for k in names)==c["images"]
            for k in names:
                if k in table:
                    segments.append(dict(**head,stratum=k,**outcome(Counter(table[k]))))
    for key,c in sorted(group.items()):
        head=dict(zip(("dataset","role","mode","corner","product","size"),key))
        parts.append(dict(**head,**outcome(c)))
    out.add("pooled",overall)
    out.add("strata",segments)
    out.add("products",parts)
    out.end()


if __name__=="__main__":
    main()

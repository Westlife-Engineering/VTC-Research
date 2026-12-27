"""D58. Check the unordered pairs independently and count sets passing all subset checks up to order two."""
from collections import defaultdict
import csv
from functools import lru_cache
from itertools import combinations

from reference_tables import Export
from study import INDEX,get,path_for,sha

EVENTS=("gate","alarm","fixed","search")
SIZES=("A","combined","tiny","normal","other","anomaly","calibration")


def polynomial(quiet,edges):
    """Enumerate sizes of complete subgraphs without keeping donor identities."""
    adj={i:0 for i in quiet}
    for a,b in edges:
        assert a<b and a in adj and b in adj
        adj[a]|=1<<b
        adj[b]|=1<<a
    @lru_cache(None)
    def count(mask):
        if not mask:
            return (1,)
        choose=min((i for i in adj if mask&(1<<i)),key=lambda i:(mask&adj[i]).bit_count())
        reduced=mask^(1<<choose)
        exclude=count(reduced)
        include=(0,*count(reduced&adj[choose]))
        return tuple(a+b for a,b in zip(exclude+(0,)*max(0,len(include)-len(exclude)),
                                           include+(0,)*max(0,len(exclude)-len(include)),strict=True))
    ans=count(sum(1<<i for i in quiet))
    assert ans[0]==1 and (ans+(0,0))[1:3]==(len(quiet),len(edges))
    assert (ans+(0,0,0))[3]==sum((a,b) in edges and (a,c) in edges and (b,c) in edges
                                 for a,b,c in combinations(sorted(quiet),3))
    return ans


def check_product(data,summary):
    ds,p,size=next(iter(data.values()))["key"]
    n=next(iter(data.values()))["n"]
    assert set(data)==set(combinations(range(n),2))
    for event in EVENTS:
        s=summary[ds,p,size,event]
        assert len(data)==int(s["eligible"])
        one={};edges=set();flips=synergy=cancel=lost=0
        for (a,b),row in data.items():
            left,right,changed,new,back=row[event]
            assert one.setdefault(a,left)==left and one.setdefault(b,right)==right
            assert changed+back-new>=max(left,right) and changed+back-new<=left+right
            if not left and not right:
                assert not back and new==changed
                if not changed:
                    edges.add((a,b))
            if event=="search":
                assert not back
            flips+=changed;synergy+=new;cancel+=back
            lost+=int((left or right)>0 and not changed)
        quiet={i for i,changes in one.items() if not changes}
        assert len(quiet)==int(s["single_zero"]) and len(edges)==int(s["zero_then_zero"])
        assert (flips,synergy,cancel,lost)==tuple(int(s[k]) for k in ("flips","synergy","cancelled","changed_then_zero"))
        counts=polynomial(quiet,edges)
        yield dict(dataset=ds,product=p,size=size,event=event,n=n,single=len(quiet),pairs=len(edges),
                   triples=(counts+(0,0,0))[3],largest=len(counts)-1,count_largest=counts[-1])


def main():
    ex=Export("D58")
    metadata=ex.source("D58","summary.json")
    summary=ex.source("D58","summary.csv")
    by_key={(r["dataset"],r["product"],r["size"],r["event"]):r for r in summary}
    assert len(by_key)==len(summary)==(27+3)*len(SIZES)*len(EVENTS)
    target=path_for("D58","out/pairs.csv")
    ex.sources["D58/pairs.csv"]=dict(source=get(INDEX/"D58.json")["run_id"],sha256=sha(target))
    counts=defaultdict(dict);rows=0
    with target.open() as file:
        for r in csv.DictReader(file):
            ds,p,z=r["dataset"],r["product"],r["size"]
            key=ds,p,z
            assert z in SIZES
            rows+=1
            if not int(r["images"]):
                assert all(not r[e+"_changed"] and not int(by_key[ds,p,z,e]["eligible"]) for e in EVENTS)
                continue
            pair=int(r["left"]),int(r["right"])
            assert pair not in counts[key]
            counts[key][pair]=dict(key=key,n=int(r["references"]),
                **{e:tuple(int(r[e+"_"+k]) for k in ("left","right","changed","synergy","cancelled")) for e in EVENTS})
    assert rows==metadata["pairs"]*len(SIZES)
    checks=[x for data in counts.values() for x in check_product(data,by_key)]
    for z in SIZES:
        for e in EVENTS:
            for d in ("VisA","MVTec","ALL"):
                selected=[x for x in checks if x["size"]==z and x["event"]==e and (x["dataset"]==d or d=="ALL")]
                totals=by_key[d,"ALL",z,e]
                assert sum(r["single"] for r in selected)==int(totals["single_zero"])
                assert sum(r["pairs"] for r in selected)==int(totals["zero_then_zero"])
    ex.add("summary",summary)
    ex.add("subsets",checks)
    ex.end()


if __name__=="__main__":main()

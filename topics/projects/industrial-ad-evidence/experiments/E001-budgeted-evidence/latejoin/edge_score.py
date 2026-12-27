"""PS02. Use only visible text/token boundaries. Never prefer the option from the true answer."""
from collections import defaultdict
import numpy as np
from common import parent_file,read_jsonl,save,sha
from identical.freeze import restore
import sys
from latejoin.markers import KEYS,RETEST,pick
from latejoin.score import pair,rows
from scorecard import parents,read,table


def select(model,markers,keys):
    records = [r for scene in markers for r in scene["records"]]
    for k in keys:
        visits = [set(pick(c,k)) for c in records]
        sizes = [len(z) for z in visits]
        count = lambda name:[len(z.intersection(c[name])) for z,c in zip(visits,records,strict=True)]
        ends = count("ends")
        terms = count("lex")
        ratio = (0.25 if k.startswith("mean") else 1)*sum(sizes)/sum(c["n"] for c in records)
        yield dict(model=model,arm=k,texts=len(records),n=sum(sizes),min_read=min(sizes),max_read=max(sizes),
            read_avg=np.mean(sizes),relative=ratio,ends_min=min(ends),ends_max=max(ends),ends=np.mean(ends),
            lex_min=min(terms),lex_max=max(terms),lex=np.mean(terms),bare=sum(sum(c["bare"]) for c in records),
            immediate=sum(sum(j==i+1 for i,j in zip(c["lex"],c["ends"])) for c in records))


def contrast(model,group,data,rest):
    comparisons = (("options","full"),("options","no_options"),("options_only","options"),
                ("newline","prev"),("newline","F4"),("newline","label"),("newline","post4"),("newline","lex"),
                ("mean_options","mean"),("options_only","Fq"))
    if rest:
        comparisons = (("lex","newline"),("lex","first"),("rare","lex"),("mean_lex","mean"),
                       ("lex","mean"),("options_only","full"),("options_only","no_options"))
    for a,b in comparisons:
        for k in ("hits","same","four","d","mae","abs_d"):
            unit = 4 if k in ("hits","same") else 1
            delta = np.array([x[a][k]-x[b][k] for x in data])/unit
            lo,hi = np.quantile(delta[np.random.default_rng(2712).integers(len(data),size=(4096,len(data)))].mean(1),[.025,.975])
            yield dict(model=model,group=group,left=a,right=b,quantity=k,pairs=len(data),delta=delta.mean(),
                greater=int((delta>0).sum()),lower=int((delta<0).sum()),lo=lo,hi=hi)


def main():
    ids = parents()
    rest = len(sys.argv)==2 and sys.argv[1]=="rest"
    data = restore(ids[0],"rest" if rest else "pilot")
    keys = RETEST if rest else KEYS
    quality,comparison,audit,alloc,matches = [],[],[],[],[]
    for model,rid,source in zip(("7B","LLaVA7"),ids[1:3],ids[3:5],strict=True):
        h,mark = read(rid),read(source)
        assert h["model"]==mark["model"]==model and tuple(h["arms"])==tuple(mark["keys"])==keys
        assert h["inputs"][0]==mark["inputs"][0]==ids[0] and h["inputs"][4]==source
        assert h["inputs"][1 if rest else 5]==mark["inputs"][1]
        p = parent_file(rid,"join.jsonl")
        q = parent_file(source,"slots.jsonl")
        assert sha(p.read_bytes())==h["digest"] and sha(q.read_bytes())==mark["digest"]
        items,markers = read_jsonl(p),read_jsonl(q)
        alloc.extend(select(model,markers,keys))
        groups,checks = defaultdict(list),defaultdict(list)
        assert len(items)==len(data)==len(markers)==(105 if rest else 24)
        for ((d,rs),item,m) in zip(data,items,markers,strict=True):
            assert item["uid"]==m["uid"] and all(c["n"]==item["n"] for c in m["records"])
            per = pair(d,item,h["tokens"],keys)
            for g in ("all",d["task"],"abnormal" if d["task"] not in ("analysis","object") else "normal"):
                groups[g].append(per)
            if rest:
                c,v = m["records"]
                for key in ("first","rare"):
                    a,b = [tuple(z["lex"])!=tuple(z[key]) for z in (c,v)]
                    assert a==b
                    if a:
                        groups[key+"_changed"].append(per)
                    else:
                        assert all(u["arms"]["lex"]==u["arms"][key] for u in item["cases"])
                groups["shared" if max(c["share"])>1 else "unique"].append(per)
                exact = all(all(z["bare"]) and all(a+1==b for a,b in zip(z["lex"],z["ends"])) for z in (c,v))
                groups["clean" if exact else "punctuation"].append(per)
                matches.append(dict(model=model,n=4,same=sum(x==y for x,y in zip(c["first"],c["lex"])),
                         repeated=sum(k>1 for k in c["share"]),moved=sum(x!=y for x,y in zip(c["lex"],c["rare"])),
                         rare_repeated=sum(k>1 for k in c["occurrence"])))
            for r in item["cases"]:
                for k,v in r["checks"].items():
                    checks[k].append(v)
        assert len(groups["abnormal"])==(76 if rest else 16) and len(groups["normal"])==(29 if rest else 8)
        for g,parts in groups.items():
            quality.extend(rows(model,g,parts,keys))
            if g in ("all","abnormal","normal","first_changed","rare_changed","clean","punctuation"):
                comparison.extend(contrast(model,g,parts,rest))
        for key,values in checks.items():
            assert len(values)==2*len(data)
            audit.append(dict(model=model,control=key,n=2*len(values),same=sum(x["same"] for x in values),
                peak=max(x["max_error"] for x in values)))
    for name,items in (("quality",quality),("access",alloc),("changes",comparison),("audit",audit)):
        table(name+".csv",items)
    if matches:
        table("overlap.csv",[dict(model=k,**{u:sum(m[u] for m in matches if m["model"]==k)
            for u in ("n","same","repeated","moved","rare_repeated")}) for k in ("7B","LLaVA7")])
    save("summary.json",dict(inputs=ids,n=len(data),arms=keys))


if __name__=="__main__":
    main()

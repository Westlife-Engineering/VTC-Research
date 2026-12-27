"""PQ00. Select changed-annotation pairs from corrected MMAD, prior to inference."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import re

from common import OUT,expired,parent_file,read_jsonl,save,sha
from identical.count import cleaned,split
from identical.freeze import INDEX,freeze
from multitask.panel import key,rgb
from multitask.release import TASKS,MMAD_SHA,manifest
from scorecard import parents,read,table

SEED = "PQ.20261227.v1"
CAP = {"VisA":3, "GoodsAD":3, "MVTec-AD":1}
TASK = {"appearance":TASKS[3],"type":TASKS[1],"effect":TASKS[4]}
FIELDS = (*TASK,"given_type","given_appearance")


def ticket(*ids):
    return sha("/".join((SEED,*ids)).encode())


def words(text):
    return set(re.findall("[a-z0-9]+",text.lower()))-{"a","an","the","of","in","on","or","and","is","it","to"}


def extract(r):
    if r["status"]!="abnormal" or r["source"] not in CAP:
        return
    qs = {q["task"]:q for q in r["questions"]}
    if len(qs)!=len(r["questions"]) or set(qs)!=set(TASKS[:5]):
        return
    if split(qs[TASKS[0]])[-1].strip(". ").lower()!="yes":
        return
    ans = {k:split(qs[t])[-1].strip() for k,t in TASK.items()}
    if any(INDEX.search(s) or "\n" in s or not words(s) for s in ans.values()):
        return
    return ans


def eligible(x,y):
    a,b = x[0],y[0]
    if a["source"]!=b["source"] or a["category"]!=b["category"] or a["id"]==b["id"]:
        return False
    if a["source"]!="VisA" and Path(a["id"]).parent.name==Path(b["id"]).parent.name:
        return False
    if a["source"]=="GoodsAD" and key(a)!=key(b):
        return False
    for k in TASK:
        l,r = words(x[1][k]),words(y[1][k])
        if not l-r or not r-l or (k=="type" and l&r):
            return False
    return True


def choose(rows,mf,mu):
    clean = cleaned(rows,mf)
    done = read_jsonl(parent_file(mu,"pairs.jsonl"))
    assert done==freeze(clean)
    past = {uid for d in done for uid in d["images"]}
    blocked = {key(r) for r in rows if r["id"] in past}
    pool = defaultdict(list)
    for r in clean:
        ans = extract(r)
        if key(r) not in blocked and ans:
            pool[r["source"],r["category"]].append((r,ans))
    out,stats,used = [],[],set()
    for (src,c),group in sorted(pool.items()):
        expired()
        edges = []
        for x,y in combinations(group,2):
            if eligible(x,y):
                x,y = sorted((x,y),key=lambda u:ticket("side",u[0]["id"]))
                edges.append((ticket(x[0]["id"],y[0]["id"]),x,y))
        n,types = 0,set()
        for uid,x,y in sorted(edges):
            keys = {key(x[0]),key(y[0])}
            pair = frozenset(frozenset(words(u[1]["type"])) for u in (x,y))
            if keys & used or pair in types:
                continue
            used.update(keys)
            types.add(pair)
            out.append(dict(uid=uid,source=src,category=c,ids=[u[0]["id"] for u in (x,y)],
                            digests=[u[0]["sha256"] for u in (x,y)],answers=[x[1],y[1]]))
            n+=1
            if n==CAP[src]:
                break
        stats.append(dict(source=src,category=c,images=len(group),edges=len(edges),pairs=n))
    assert out and len(out)*2==len({h for p in out for h in p["digests"]})
    return out,stats


def restore(panel):
    h = read(panel)
    assert h["manifest"]==MMAD_SHA and h["seed"]==SEED
    rows = manifest()
    out,_ = choose(rows,*h["inputs"][:2])
    assert read_jsonl(parent_file(panel,"pairs.jsonl"))==out
    byid = {r["id"]:r for r in rows}
    return [(p,[byid[i] for i in p["ids"]]) for p in out]


def main():
    ids = parents()
    rows = manifest()
    out,stats = choose(rows,*ids[:2])
    lookup = {r["id"]:r for r in rows}
    pixels = set()
    with (OUT/"pairs.jsonl").open("x") as f:
        for d in out:
            expired()
            for i in d["ids"]:
                im = rgb(lookup[i])
                pixels.add((im.size,sha(im.tobytes())))
            print(json.dumps(d,ensure_ascii=False),file=f)
    assert len(pixels)==2*len(out)
    table("scope.csv",stats)
    save("summary.json",dict(inputs=ids,manifest=MMAD_SHA,n=len(out),seed=SEED,cap=CAP))


if __name__=="__main__":
    main()

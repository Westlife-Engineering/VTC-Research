"""MU01. Disjoint natural pairs with the same text and alternatives, but different answers."""
from collections import Counter,defaultdict
from itertools import combinations,zip_longest
import json
import re
from string import ascii_uppercase as ABC

from common import OUT,expired,parent_file,read_jsonl,save,sha
from identical.count import cleaned,records,split
from multitask.panel import key
from multitask.release import SOURCES,manifest
from scorecard import parents,read,table

SEED = "MU01.v1/20261227"
LIMIT = {"reason":6,"describe":8,"analysis":24,"object":14,"class":40,"loc":40}
INDEX = re.compile(r"\b(?:option|choice|answer)s?\s+[A-E]\b|\b(?:both|either)\s+[A-E]\s+(?:and|or)\s+[A-E]\b|\b(?:all|none) of (?:the )?above\b",re.I)


def tag(*x):
    return sha((SEED+"/"+"/".join(x)).encode())


def prompts(stem,order,a,b):
    left,right = order.index(a),order.index(b)
    assert left!=right
    alt = list(order)
    alt[left],alt[right] = alt[right],alt[left]
    result = []
    for seq in (list(order),alt):
        result.append(dict(prompt=stem+"".join(f"{ABC[i]}. {s}\n" for i,s in enumerate(seq)),
                           options=seq,targets=[ABC[seq.index(x)] for x in (a,b)]))
    assert result[0]["targets"]==result[1]["targets"][::-1]
    return result


def buckets(rows):
    groups = defaultdict(list)
    for z in records(rows):
        if not z:
            continue
        r,q,t,s,o,a = z
        if t not in LIMIT or INDEX.search(s) or any(INDEX.search(x) for x in o):
            continue
        if r["status"]!=("normal" if t in ("analysis","object") else "abnormal"):
            continue
        groups[t,r["source"],r["category"],s,tuple(sorted(o))].append((r,q,o,a))
    pools = defaultdict(lambda:defaultdict(list))
    for (t,source,cat,s,options),members in groups.items():
        for x,y in combinations(members,2):
            if x[3]==y[3] or key(x[0])==key(y[0]):
                continue
            if tag("side",x[1]["id"])>tag("side",y[1]["id"]):
                x,y = y,x
            same = x[2]==y[2]
            pools[t][same,source,cat].append((tag("edge",x[1]["id"],y[1]["id"]),s,x,y))
    return pools


def propose(pool,exact):
    groups = [(k,sorted(g,key=lambda x:x[0])) for k,g in pool.items() if k[0]==exact]
    groups.sort(key=lambda z:tag(z[0][1],z[0][2]))
    for block in zip_longest(*(g for k,g in groups)):
        yield from (e for e in block if e)


def freeze(rows):
    pools = buckets(rows)
    used,out = set(),[]
    queues = {}
    for t in LIMIT:
        # Round-robin across categories, alternate raw exact with reordered prompts.
        queue = []
        for chunk in zip_longest(propose(pools[t],True),propose(pools[t],False)):
            queue.extend([z for z in chunk if z])
        queues[t] = iter(queue)
    done = Counter()
    while queues:
        for t in list(queues):
            for h,s,x,y in queues[t]:
                keys = {key(x[0]),key(y[0])}
                assert len(keys)==2
                if used&keys:
                    continue
                used.update(keys)
                a,b = x[3],y[3]
                src,cat = x[0]["source"],x[0]["category"]
                assert src==y[0]["source"] and cat==y[0]["category"] and a!=b
                v = prompts(s,x[2],a,b)
                assert v[0]["prompt"]==x[1]["prompt"]
                out.append(dict(uid=h,task=t,source=src,category=cat,rank=done[t],pilot=done[t]<4,
                                same_order=x[2]==y[2],same_original=x[1]["original_task"]==y[1]["original_task"],
                                images=[x[0]["id"],y[0]["id"]],questions=[x[1]["id"],y[1]["id"]],
                                digests=[x[0]["sha256"],y[0]["sha256"]],views=v))
                done[t]+=1
                if done[t]==LIMIT[t]:
                    del queues[t]
                break
            else:
                del queues[t]
        expired()
    assert len(used)==2*len(out)==len({a for z in out for a in z["digests"]})
    return out


def restore(frozen,part="all"):
    assert part in ("pilot","rest","all")
    rows = manifest()
    h = read(frozen)
    assert h["seed"]==SEED
    jobs = read_jsonl(parent_file(frozen,"pairs.jsonl"))
    cleaned_ = cleaned(rows,h["inputs"][0])
    assert jobs==freeze(cleaned_)
    by_id = {r["id"]:r for r in cleaned_}
    return [(d,[by_id[i] for i in d["images"]]) for d in jobs
            if part=="all" or d["pilot"]==(part=="pilot")]


def main():
    ids = parents()
    jobs = freeze(cleaned(manifest(),ids[0]))
    with (OUT/"pairs.jsonl").open("x") as f:
        for d in jobs:
            print(json.dumps(d,ensure_ascii=False,separators=(",",":")),file=f)
    rows = []
    for t in LIMIT:
        for s in ("all",*SOURCES):
            g = [x for x in jobs if x["task"]==t and s in ("all",x["source"])]
            rows.append(dict(task=t,source=s,n=len(g),pilot=sum(x["pilot"] for x in g),
                       raw=sum(x["same_order"] for x in g),same_original=sum(x["same_original"] for x in g),
                       categories=len({(x["source"],x["category"]) for x in g}),
                       prompts=len({x["views"][0]["prompt"] for x in g})))
    table("balance.csv",rows)
    save("summary.json",dict(inputs=ids,seed=SEED,n=len(jobs),tasks=list(LIMIT),
                             pilot=sum(x["pilot"] for x in jobs),limits=LIMIT))


if __name__=="__main__":
    main()

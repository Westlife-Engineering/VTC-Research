"""MU00. Which naturally repeated questions change their official answer with the image?"""
from collections import Counter,defaultdict
from string import ascii_uppercase as ABC
import sys

from common import expired,parent_file,read_jsonl,save
from multitask.panel import key,select
from multitask.release import manifest,TASKS,SHORT
from scorecard import parents,table

TASK = dict(zip(TASKS,SHORT,strict=True))


def split(q):
    options = tuple(q["options"])
    tail = "".join(f"{ABC[i]}. {s}\n" for i,s in enumerate(options))
    text = q["prompt"]
    assert text.startswith("Question: ") and text.endswith(" \n"+tail)
    return text[:-len(tail)],options,options[ABC.index(q["answer"])]


def records(rows):
    for r in rows:
        for q in r["questions"]:
            stem,ops,ans = split(q)
            normalized = [" ".join(x.split()).casefold().rstrip(". ") for x in ops]
            if len(set(normalized))<len(ops) or min(map(len,normalized))==0:
                yield None
                continue
            yield (r,q,TASK[q["task"]],stem,ops,ans)


def cleaned(rows,mf):
    shared,excluded,frozen = select(rows)
    if mf:
        assert read_jsonl(parent_file(mf,"panel.jsonl"))==frozen
    keys = {r["id"] for r in frozen}
    reserved = {key(r) for r in rows if r["id"] in keys}
    used = {x for r in frozen for x in (r["sha"],r["ref"])}|shared
    # Count only query assets, without inserting references into the new prompts.
    return [r for r in rows if key(r) not in reserved and r["sha256"] not in used
            and r["reference_sha256"] not in shared]


def count(g):
    # One unit may give distinct answers across views. Count valid cross-unit
    # edges by subtraction, not by retaining only the first view.
    def pairs(x):
        hist = Counter(v[1] for v in x)
        return (len(x)**2-sum(i*i for i in hist.values()))//2
    views = defaultdict(list)
    for k,v in g:
        views[k].append((k,v))
    x = pairs(g)-sum(pairs(u) for u in views.values())
    eligible = {k for k,v in g if any(w!=v and u!=k for u,w in g)} if x else set()
    return x,eligible


def relation(rows):
    output = []
    valid = [r for r in rows if r]
    for mode in ("exact","reordered"):
        for same in ("any","source","category"):
            groups = defaultdict(list)
            for r,q,t,s,o,a in valid:
                cat = () if same=="any" else (r["source"],) if same=="source" else (r["source"],r["category"])
                opts = o if mode=="exact" else tuple(sorted(o))
                groups[t,s,opts,cat].append((key(r),a))
            agg = defaultdict(Counter)
            units = defaultdict(set)
            for (t,s,o,c),g in groups.items():
                n,ok = count(g)
                agg[t].update(dict(stems=1,repeated=int(len(g)>=2),questions=len(g),edges=n,
                                   changing=int(n>0),options=len(o)*int(n>0)))
                units[t].update(ok)
            for t in SHORT:
                output.append(dict(mode=mode,scope=same,task=t,units=len(units[t]),**agg[t]))
            expired()
    return output


def main():
    inputs = parents()[:int(sys.argv[1])]
    rows = manifest()
    sample = cleaned(rows,inputs[0])
    obs = list(records(sample))
    rowsum = relation(obs)
    table("natural.csv",rowsum)
    save("summary.json",dict(inputs=inputs,images=len(rows),eligible=len(sample),questions=len(obs),
                             excluded=sum(x is None for x in obs)))


if __name__=="__main__":
    main()

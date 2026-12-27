"""Check answers outside the two nominal first tokens, before judging should-generate cases."""
from collections import Counter, defaultdict
import re
import sys

from transformers import AutoTokenizer
from binding.panel import target
from common import expired, parent_file, read_jsonl, save
from engine import WEIGHTS
from contrast.assets import directory
from scorecard import parents, read, table


def categorize(text, gold, other):
    s = text.lower()
    ans = re.findall(r"\b("+gold.lower()+"|"+other.lower()+r")\b",s)
    if set(ans) == {gold.lower()}:
        return "hit"
    if set(ans) == {other.lower()}:
        return "miss"
    return "both" if ans else "none"


def main():
    pp = parents()[:int(sys.argv[1])]
    tok, sums, words, seen = {}, defaultdict(Counter), Counter(), set()
    for run in pp:
        h = read(run)
        model = h["model"]
        if model not in tok:
            tok[model] = AutoTokenizer.from_pretrained(WEIGHTS if model=="3B" else directory("7B"),
                                                       local_files_only=True,use_fast=False)
        t = tok[model]
        for r in read_jsonl(parent_file(run,"predictions.jsonl")):
            expired()
            key = (model,r["group"],r["size"],r["c"],r["s"])
            assert key not in seen
            seen.add(key)
            for a,z in r["arms"].items():
                for q,ids,v,j in zip(h["qs"],h["tokens"],z["pair"],z["top"],strict=True):
                    y = int(target(q,r["c"],r["s"])<0)
                    answers = q["answers"]
                    assert [t.decode([k]) for k in ids] == answers
                    text = t.decode([j])
                    cls = categorize(text,answers[y],answers[1-y])
                    c = sums[model,r["size"],a,q["task"]]
                    c.update({"n":1,"strict":int(v[y]>v[1-y]),"tie":int(v[y]==v[1-y]),
                              "chosen":int(ids[y]==j),cls:1})
                    words[model,q["task"],j,text] += 1
    table("word.csv",[dict(model=m, size=s, arm=a, task=q, **{k:c[k] for k in
                       ("n","strict","tie","chosen","hit","miss","both","none")}) for (m,s,a,q),c in sums.items()])
    table("vocab.csv",[dict(model=m,task=q,token=j,word=repr(x),n=n) for (m,q,j,x),n in words.most_common()])
    save("summary.json",dict(inputs=pp, conditions=len(seen), tokens=len(words)))


if __name__ == "__main__":
    main()

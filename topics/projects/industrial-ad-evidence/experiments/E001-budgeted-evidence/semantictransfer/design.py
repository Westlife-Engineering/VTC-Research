"""OS03. Use only public product candidates and previously frozen cell budgets."""
import numpy as np

from common import parent_file,read_jsonl,sha
from handbook.panel import CHAPTERS,questions
from scorecard import read
from semanticbudget.groups import LEVELS,spans
from semanticbudget.layout import ALL

ARMS = ("full","uniform","semantic","foreign","visual","random")
AXES = {"x":("left","right"),"y":("top","bottom")}
KEYS = tuple(q+str(j) for q in (*AXES,"kind") for j in (0,1))
LIMIT = 6


def prompts(c,book):
    words = questions(c,book)
    out = {}
    for axis,choices in AXES.items():
        for j in (0,1):
            out[axis+str(j)] = (
                f"This {c} has a defect. In which half of the image is the defect located?\n"
                f"A. {choices[j]} half.\nB. {choices[1-j]} half.\nReply with the option letter only.")
    out.update({"kind"+str(j):words["label"+str(j)] for j in (0,1)})
    assert tuple(out)==KEYS
    return out


def panel(ids,phase,part):
    assert phase in ("pilot","rest") and part in ("all","0","1")
    h = read(ids[1])
    assert h["inputs"][0]==ids[0] and h["methods"]==list(ALL)
    q = parent_file(ids[0],"queries.jsonl")
    assert sha(q.read_bytes())==read(ids[0])["queries"]
    data = read_jsonl(q)
    routes = read_jsonl(parent_file(ids[1],"routes.jsonl"))
    assert len(data)==len({u["sha256"] for u in data})==len({u["ticket"] for u in data})==96
    jobs = []
    for u,v in zip(data,routes,strict=True):
        assert u["sha256"]==v["digest"]
        assert all(u[k]==v[k] for k in ("ticket","category","split"))
        if u["split"]!=phase or part!="all" and list(CHAPTERS).index(u["category"])%2!=int(part):
            continue
        levels = {a:np.array(v["layouts"][ALL.index(a)]) for a in ARMS}
        assert (levels["full"]==2).all() and (levels["uniform"]==1).all()
        assert all(np.array_equal(np.sort(levels[k]),LEVELS) for k in ARMS[2:])
        jobs.append((u,levels))
    assert len(jobs)==(32 if phase=="pilot" else 64)//(1 if part=="all" else 2)
    return jobs


def anchors(levels):
    return [int(g[0]) for g in spans(levels)]

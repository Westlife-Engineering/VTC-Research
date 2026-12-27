"""Balanced within-picture comparisons. Each compared reader sees the same five layouts."""
import numpy as np

from common import parent_file,read_jsonl
from semanticbudget.language_score import association,collect as llava
from semanticbudget.layout import ALL
from semantictransfer.design import ARMS


def relative(rows,ids):
    routes = {r["digest"]:r for r in read_jsonl(parent_file(ids[1],"routes.jsonl"))}
    others = {}
    for rid in ids[3:]:
        phase,data,_ = llava([*ids[:3],rid])
        assert phase in ("pilot","rest")
        for label,ans in data:
            d = label["digest"]
            assert d not in others
            others[d] = {a:np.mean(ans[a,"label"]["score"]) for a in ARMS}
    assert set(others)=={r["digest"] for r in rows if r["phase"]=="pilot" or len(others)==96}
    result = []
    for phase in ("pilot","rest","all"):
        records = [r for r in rows if phase=="all" or r["phase"]==phase]
        if not records:
            continue
        for arms in (ARMS[1:],ARMS[2:]):
            categories = {"kind":[(r,"kind",r["kind"]) for r in records],
                          "whole":[(r,k,y) for r in records for k,y in r["whole"].items()]}
            for task,items in categories.items():
                def one(r,k,y,a):
                    # Pair-order means are independent of the answer. Sign alignment is only done for scoring.
                    d = r["digest"]
                    x = r["by"][a]
                    q = x["answers"][k]
                    s = 1-2*y
                    v = dict(qwen=s*np.mean(q["z"]),right=q["p"].count(y),fine=x["fine"])
                    if task=="kind":
                        v["clip"] = s*routes[d]["gap"][ALL.index(a)][0]
                        if d in others:
                            v["llava"] = s*others[d][a]
                    else:
                        levels = x["layout"]
                        count = (4**levels).sum(axis=0 if k=="x" else 1)
                        assert count.sum()==144
                        v["density"] = s*(count[:3].sum()-count[3:].sum())
                    return v
                z = [[one(r,k,y,a) for a in arms] for r,k,y in items]
                methods = [("fine","qwen"),("fine","right")]
                if task=="kind":
                    methods.extend([("clip","qwen"),("clip","right")])
                    if all("llava" in u[0] for u in z):
                        methods.extend([("clip","llava"),("llava","qwen")])
                else:
                    methods.extend([("density","qwen"),("density","right")])
                for u,v in methods:
                    x,b = (np.array([[a[g] for a in line] for line in z]) for g in (u,v))
                    result.append(dict(phase=phase,task=task,n=len(items),layouts=len(arms),first=u,
                        second=v,within=association(x,b),overall=np.corrcoef(x.ravel(),b.ravel())[0,1]))
    return result

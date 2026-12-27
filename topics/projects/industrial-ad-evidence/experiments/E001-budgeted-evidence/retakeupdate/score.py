"""RE01. Distinguish joint transcription, per-position answers and paired reversals."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import re
import unittest

from common import parent_file, read_jsonl, save
from retakeupdate.panel import load
from retakeupdate.read import ARMS, layout, prompts
from scorecard import parents, read, table


def parse(answer, n):
    raw = answer["raw"].strip()
    if answer["stop"]=="eos" and len(raw)==n and re.fullmatch(r"[0-9?]+",raw):
        return raw
    return "-"*n


def measure(g, pred):
    want = g["goal"]
    old, new, c = g["masks"][1], g["masks"][0], g["role"][2]
    return dict(exact=want==pred, valid="-" not in pred,
                old=pred[old]==want[old], new=old!=new and pred[new]==want[new],
                shared=pred[c]==want[c], stale=bool(g["edit"]) and pred[c]==g["words"][0][c],
                filled=old==new and pred[old].isdigit(),
                spurious=sum(p=="?" and w!="?" for p,w in zip(pred,want,strict=True)))


def paired(rows, axis):
    groups = defaultdict(list)
    for g, value, flag in rows:
        key = [g["product"], g["i"], g["j"], g["reverse"]]
        if axis=="reverse":
            key.pop()
        elif axis=="old":
            key.pop(1+g["reverse"])
        else:
            assert axis=="new"
            key.pop(2-g["reverse"])
        groups[tuple(key)].append((g,value,flag))
    assert len(groups)==24
    out = []
    for (x,a,fa),(y,b,fb) in groups.values():
        if axis=="reverse":
            assert x["images"][:2]==y["images"][:2][::-1]
            j = x["role"][2]
        else:
            old = int(axis=="old")
            assert x["images"][old]==y["images"][old]
            assert x["images"][1-old]!=y["images"][1-old]
            j = x["masks"][old]
        expected = [j] if axis!="reverse" or x["edit"] else []
        assert [k for k in range(3) if x["goal"][k]!=y["goal"][k]]==expected
        out.append(dict(exact=fa["exact"] and fb["exact"],
                        change=a[j]==x["goal"][j] and b[j]==y["goal"][j],
                        same=a==b))
    return out


def totals(rows):
    return {k:sum(z[k] for z in rows) for k in rows[0]}


def scores(raw, mode, task, arm):
    out = []
    for row in raw:
        g = row["case"]
        if g["mode"]!=mode:
            continue
        a = row["arms"][arm]["answers"]
        pred = parse(a[0],3) if task=="code" else "".join(parse(z,1) for z in a[1:])
        out.append((g,pred,measure(g,pred)))
    return out


def main():
    ids = parents()
    h = read(ids[0])
    assert h["model"]=="3B" and h["n"]==120 and h["cap"]==8
    assert h["prompts"]==[prompts(False),prompts(True)] and h["arms"]==list(ARMS)
    assert h["positions"]==[s[0] for s,_ in layout()[0]] and h["slots"]==layout()[1]
    data = load(h["inputs"][0])
    raw = read_jsonl(parent_file(ids[0],"pred.jsonl"))
    seen = {}
    for g,r in zip(data,raw,strict=True):
        assert g==r["case"] and list(r["arms"])==list(ARMS)
        if g["mode"]=="missing":
            assert r["arms"]["L"]==r["arms"]["P"]
            if not g["edit"]:
                assert all(r["arms"]["L"]==r["arms"][a] for a in ("U","K","M"))
        else:
            assert r["arms"]["U"]["digest"]!=r["arms"]["L"]["digest"]
        for a,item in r["arms"].items():
            if a in ("L","P"):
                assert item["digest"]==h["images"][g["images"][1+(a=="P")]]["content"]
            assert len(item["answers"])==4
            assert seen.setdefault(item["digest"],item["answers"])==item["answers"]
            for y in item["answers"]:
                assert 0<len(y["tokens"])<=8 and y["stop"] in ("eos","cap")
                assert (y["tokens"][-1] in (151643,151645))==(y["stop"]=="eos")
    assert len(seen)==h["calls"]
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/"tests"),
                                                 pattern="test_retakeupdate*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful() and result.testsRun>=4
    groups, effects, details = [], [], []
    for mode, task in product(("static","edit","missing"), ("code","slots")):
        metrics = {}
        for arm in ARMS:
            rows = scores(raw,mode,task,arm)
            assert len(rows)==(24 if mode=="missing" else 48)
            stats = [f for g,p,f in rows]
            details.extend(dict(uid=g["uid"], task=task, arm=arm, expected=g["goal"], pred=p, **f)
                           for g,p,f in rows)
            z = dict(mode=mode, task=task, arm=arm, n=len(rows), **totals(stats))
            for feature in ("exact","stale"):
                z[feature+"_products"] = len({g["product"] for g,p,f in rows if f[feature]})
            metrics[arm] = {"exact":[f["exact"] for f in stats]}
            if mode!="missing":
                for axis in ("old","new","reverse"):
                    pair = paired(rows,axis)
                    z.update({axis+"_"+k:v for k,v in totals(pair).items()})
                    metrics[arm][axis] = [f["exact"] for f in pair]
                    if axis=="reverse" and arm=="M":
                        assert z["reverse_same"]==24
                    if axis=="old" and arm=="L":
                        assert z["old_same"]==24
            groups.append(z)
        for arm in ARMS:
            if arm=="U":
                continue
            z = dict(mode=mode,task=task,source=arm,target="U")
            for name,vals in metrics["U"].items():
                pairs = list(zip(metrics[arm][name],vals,strict=True))
                z[name+"_up"] = sum(b and not a for a,b in pairs)
                z[name+"_down"] = sum(a and not b for a,b in pairs)
            effects.append(z)
    table("details.csv",details)
    table("groups.csv",groups)
    table("effects.csv",effects)
    save("summary.json",dict(inputs=ids,n=len(raw),calls=h["calls"],tests=result.testsRun,
                             checks=[z["top_match"] for z in h["checks"]]+[z["top"] for z in h["pair_checks"]]))


if __name__=="__main__":
    main()

"""PP02. Keep the original six direct OY questions, compare quadrants to PP01."""
from collections import defaultdict
import torch
from batchisolate.mask import MODES
from batchisolate.read import decode, layout
from batchisolate.score import clauses
from batchlogic.design import prompts, RULES, parse
from batchlogic.swap import ARMS
from common import expired, save
from engine import tensor_hash
from fruitqa.read import setup
from locofields.freeze import dump
from scorecard import parents, read, table
from slotqa.read import spatial
from temporalqa.freeze import image, restore
from temporalqa.reader import prepare, language, assemble, WORDS, CAP


def infer(e,rd,q,old,verify):
    p = prepare(e,[image(r) for r in q["frames"]],"images",verify)
    ts = {k:language(e,p,prompts()[k],verify) for k in RULES}
    by_length = defaultdict(list)
    for k in RULES:
        by_length[ts[k]["ids"].shape[1]].append(k)
    assert sorted(map(len,by_length.values())) == [2,4]
    answers = {}
    for a in ARMS:
        expired()
        parts = [spatial(v,a) for v in p["visual"].reshape(3,196,-1)]
        v = torch.cat([t[0] for t in parts])
        ix = torch.cat([t[1]+196*i for i,t in enumerate(parts)])
        assert tensor_hash(v) == old[a]["content"]
        xx = {k:assemble(e,t,p,v,ix,False) for k,t in ts.items()}
        width = len(ix)//3
        start, = {layout(e,t,xx[k],width) for k,t in ts.items()}
        answers[a] = {}
        for m in MODES:
            anchor = {k:old[a]["answers"][k] for k in RULES}
            if m == "joint" and not verify:
                answers[a][m] = anchor
                continue
            y = answers[a][m] = {}
            for keys in by_length.values():
                for j in range(0,len(keys),2):
                    pair = keys[j:j+2]
                    z = decode(e,rd,[xx[k] for k in pair],start,width,m)
                    y.update(zip(pair,z,strict=True))
            if m == "joint":
                assert y == anchor
    return dict(key=q["key"], answers=answers)


def evaluate(rows,targets):
    answers, strict = defaultdict(dict), defaultdict(int)
    for row,t in zip(rows,targets,strict=True):
        assert row["key"] == t["key"]
        for a in ARMS:
            for m in MODES:
                y = row["answers"][a][m]
                answers[a,m][t["color"],t["record"]] = {k:parse(y[k]) for k in RULES}
                strict[a,m] += sum(parse(y[k],strict=True) is not None for k in RULES)
    return [dict(arm=a,mode=m,strict=strict[a,m],**clauses(panel,answers[a,"joint"]))
            for (a,m),panel in answers.items()]


@torch.inference_mode()
def main():
    ids = parents()
    freeze, weights, yellow, rest, counting, score = ids[:6]
    assert read(counting)["inputs"][:4] == ids[:4] and read(score)["inputs"][2] == counting
    assert read(freeze)["prompts"] == prompts()
    old = {r["key"]:r["arms"] for uid in (yellow,rest) for r in restore(uid,"outputs")}
    e, rd = setup("7B",ids,WORDS)
    rows, seen = [], set()
    for q in restore(freeze,"queries"):
        rows.append(infer(e,rd,q,old[q["key"]],q["color"] not in seen))
        seen.add(q["color"])
        print(len(rows),rd.calls,flush=True)
    assert rd.calls == 2*3*(24*2+3) and len(old) == len(rows) == 24
    table("direct.csv",evaluate(rows,restore(freeze,"targets")))
    save("summary.json",dict(inputs=ids,n=len(rows),calls=rd.calls,replay=36,cap=CAP,mapping=e.mapping,
         outputs=dump("outputs",rows),peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__ == "__main__":
    main()

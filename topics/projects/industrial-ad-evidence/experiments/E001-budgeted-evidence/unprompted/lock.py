"""OJ00. Freeze a ticket list and literal scoring protocol before generation."""
import json
from pathlib import Path

import unprompted.rubric as rubric
from amend.panel import SETS,queries,select
from common import OUT,parent_file,read_jsonl,save,sha
from scorecard import parents,read

ARMS = ("full","mean","detail")
ORDER = ("kind","where","KW","WK")
LIMIT = 52
SEED = "OJ01-caption-audit/27dec"


def rule():
    return sha(Path(rubric.__file__).read_bytes())


def subset(uid):
    v = read(uid)
    rows = read_jsonl(parent_file(uid,"labels.jsonl"))
    assert rows==select(v["inputs"][0])
    known = {x["ticket"] for x in rows if x["order"]==0}
    data = [r for r in queries(uid) if r["ticket"] in known]
    assert len(data)==24 and {r["category"] for r in data}==set(SETS)
    return data


def jobs(uid):
    h = read(uid)
    assert h["rubric"]==rule() and h["cap"]==LIMIT and h["arms"]==list(ARMS)
    assert h["questions"]=={c:rubric.questions(c) for c in SETS}
    p = parent_file(uid,"inputs.jsonl")
    assert h["inputs_sha"]==sha(p.read_bytes())
    return read_jsonl(p)


def main():
    ids = parents()
    assert tuple(rubric.TERMS)==tuple(SETS)
    out = OUT/"inputs.jsonl"
    with out.open("x") as f:
        for r in subset(ids[0]):
            assert set(r)=={"ticket","category","sha256","image","reference","reference_sha256"}
            print(json.dumps(r,separators=(",",":")),file=f)
    save("summary.json",dict(inputs=ids,n=24,inputs_sha=sha(out.read_bytes()),rubric=rule(),
         cap=LIMIT,arms=ARMS,questions={c:rubric.questions(c) for c in SETS},seed=SEED))


if __name__=="__main__":
    main()

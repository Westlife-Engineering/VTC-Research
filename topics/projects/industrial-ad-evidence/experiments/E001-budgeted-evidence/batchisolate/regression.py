"""Check the three metrics against the original OY scores and perfect answers."""
import csv
from batchisolate.score import clauses, movement, records, replace
from batchlogic.swap import ARMS, ORDERS
from common import parent_file, save
from scorecard import parents, read
from temporalqa.freeze import restore


def rows(uid,name):
    with parent_file(uid,name).open() as f:
        return list(csv.DictReader(f))


def main():
    ids = parents()
    freeze, swap, score = ids[:3]
    assert read(swap)["inputs"][-1] == score
    targets, output = restore(freeze,"targets"), restore(swap,"outputs")
    for a in ARMS:
        p = {(t["color"],t["record"]):r["outputs"][a] for t,r in zip(targets,output,strict=True)
             if t["key"] == r["key"]}
        assert len(p) == 24
        moves = {(v["order"],v["move"],v["stickers"]):v for v in movement(p)}
        for z in rows(swap,"swaps.csv"):
            if z["arm"] == a:
                v = moves[z["order"],z["move"],z["stickers"]]
                assert all(v[k] == int(z[k]) for k in ("before","after","gain","loss","change"))
        index = clauses(records(p), records(p))
        old, = [z for z in rows(score,"totals.csv") if z["scope"]=="overall" and z["route"]=="index" and z["arm"]==a]
        assert all(index[k] == int(old[j]) for k,j in (("after","correct"),("flip_after","both"),("valid","valid"),("drift","drift")))
        for z in rows(score,"position.csv"):
            if z["scope"] == "all" and z["arm"] == a:
                same = [v for v in replace(p) if v["order"]=="123" and v["asked"]==z["pos"]
                        and (v["replaced"]=="self") == (z["target"]=="1")]
                assert all(sum(v[k] for v in same)==int(z[k]) for k in ("n","both","change"))
    perfect = {(c,r):{s:[dict(raw=r[int(k)-1],stop="eos",scores=[0]*5) for k in s] for s in ORDERS} for c,r in p}
    assert all(v["both"] == v["n"] and v["change"]==(v["n"] if v["replaced"]=="self" else 0) for v in replace(perfect))
    assert [v["n"] for v in replace(perfect) if v["asked"]==v["order"]=="all"] == [108]*3
    rr = records(perfect)
    assert clauses(rr,rr)["flip_after"] == 90 and clauses(rr,rr)["drift"] == 0
    save("summary.json",dict(inputs=ids,n=len(p),arms=ARMS,checks=["moves","clauses","replace","perfect"]))


if __name__ == "__main__":
    main()

"""OU01. Textual induction, explicit instruction and two unidentifiable controls."""
from batchrule.design import CAP,FACTORS,KINDS,LETTERS
from batchrule.freeze import textrows,retrieve
from batchrule.measure import expected,score
from common import expired,save
from scorecard import dump_metrics,metric,parents,read,table


def load(uid,rid):
    h = read(rid)
    assert h["inputs"][0]==uid and h["keys"]==list(LETTERS) and h["cap"]==CAP
    ans = read(rid,"answers.json")
    rows = textrows()
    assert set(ans)=={r["uid"] for r in rows} and len(ans)==h["n"]
    data = {}
    for u in rows:
        w = "rule"+str(u["flip"]) if u["task"]=="rule" else u["query"]
        f = tuple(u[k] for k in ("site","polarity","pivot","order"))
        assert expected(w,f)==u["answer"]
        sample = data.setdefault(w,dict(q=w,obs={a:{} for a in KINDS}))
        d = sample["obs"][u["arm"]]
        assert f not in d
        d[f] = ans[u["uid"]]
    assert len(data)==6
    summary = dict(model=h["model"],unique=h["n"],checks=len(h["checks"]),matches=sum(v["match"] for v in h["checks"]),
                   diff=max(v["diff"] for v in h["checks"]))
    return list(data.values()),summary


def main():
    ids = parents()
    retrieve(ids[0])
    values,checks = [],[]
    for rid in ids[1:3]:
        expired()
        records,info = load(ids[0],rid)
        raw,swaps,factors = score(records)
        assert all(t["change"]==0 for t in swaps if t["arm"]=="base" and t["intervention"]=="change_photo")
        assert all(t["both"]==0 for t in swaps if t["arm"]=="base" and t["intervention"]=="change_photo"
                   and t["needs_change"])
        checks.append(info)
        values.append([[dict(model=info["model"],**v) for v in seq] for seq in (raw,swaps,factors)])
    assert {d["model"] for d in checks}=={"3B","7B"}
    for name,(a,b) in zip(("answers","interventions","factors"),zip(*values,strict=True),strict=True):
        table(name+".csv",a+b)
    table("replay.csv",checks)
    dump_metrics([metric("text rule "+r["model"],"mmad",r["arm"]+"."+r["group"],"change both correct",
                   r["both"],"count","interventions.csv") for z in values for r in z[1] if r["intervention"]=="change_photo"])
    save("summary.json",dict(inputs=ids,audit=checks))


if __name__=="__main__":
    main()

"""C11b3. Full order × code contrast, never label-fit an affine correction."""
import sys
from itertools import product
import numpy as np
from common import PRODUCTS,EXPAND,read_jsonl,parent_file,save
from scorecard import parents,read,table,metric,dump_metrics
from semanticpair.cards import SIGN,TEMP,CODES,COLOUR

P = PRODUCTS+EXPAND


def contrasts(events,words=COLOUR):
    """Two aligned observations of the same ordered pair, u is the target."""
    assert len(events)==2
    d = {b["order"]:b["obs"] for b in events}
    assert set(d)=={-1,1}
    results = {}
    for w in words:
        row = {}
        for code in CODES:
            a,b = [d[o][w+"."+code]["gap"] for o in (1,-1)]
            row[code] = SIGN[code]*(a-b)*.5
            row[code+"_bias"] = SIGN[code]*(a+b)*.5
        row["avg"] = (row["AB"]+row["BA"])/2
        row["ord"] = (row["AB"]-row["BA"])/2
        row["letter"] = (row["AB_bias"]-row["BA_bias"])/2
        row["side_bias"] = (row["AB_bias"]+row["BA_bias"])/2
        results[w] = row
    return results


def audit(run):
    orig = read(run)["source"]
    info = read(orig)
    events = read_jsonl(parent_file(orig,"events.jsonl"))
    groups = {}
    for r in events:
        groups.setdefault((r["id"],r["side"],r["k"]),[]).append(r)
    rows = []
    layout = "two" if info.get("two") else "one"
    for (uid,side,k),block in groups.items():
        vals = contrasts(block)
        for w in COLOUR:
            sign = 1 if w=="red" else -1
            rec = dict(layout=layout,side=side,k=k,id=uid,product=block[0]["product"],word=w,sign=sign,
                       **vals[w])
            rows.append(rec)
    summary = []
    for (side,k),p in product(info["choices"],("all",*P)):
        data = [r for r in rows if r["side"]==side and r["k"]==k and (p=="all" or p==r["product"])]
        assert [q["id"] for q in data[0::2]]==[q["id"] for q in data[1::2]]
        rec = dict(arm=f"{layout}.{side}.{k}",source=run,layout=layout,side=side,k=k,product=p,n=len(data)//2)
        for code in (*CODES,"avg","ord"):
            z = np.array([r[code]*r["sign"] for r in data])
            rec.update({f"{code}_{key}":v for key,v in dict(acc=(z>0).mean(),ties=(z==0).mean(),margin=z.mean(),
                both=(z.reshape(-1,2)>0).all(1).mean(),**{f"p{int(t*10)}":np.mean(1/(1+np.exp(-z/t))) for t in TEMP}).items()})
        ok = np.array([[r[c]*r["sign"]>0 for c in CODES[:2]] for r in data])
        rec.update(accuracy=ok.mean(),flip_right=ok.all(1).mean(),all4=ok.reshape(-1,4).all(1).mean())
        rec["passed"] = int(rec["accuracy"]>=.85 and min(rec["AB_acc"],rec["BA_acc"])>=.75 and
                            rec["flip_right"]>=.7 and rec["all4"]>=.5)
        summary.append(rec)
    return rows,summary,{(r["id"],r["side"],r["k"],r["order"]):r["hash"] for r in events}


def main():
    out,report = [],[]
    hashes = None
    for run in parents()[:1 if "confirm" in sys.argv else 2]:
        rows,summary,lookup = audit(run)
        if hashes is not None:
            assert hashes==lookup
        hashes = lookup
        out.extend(rows)
        report.extend(summary)
    accepted = sorted((r["side"],r["k"],r["layout"],r["source"]) for r in report
                      if r["product"]=="all" and r["passed"])
    table("panel.csv",report)
    table("items.csv",out)
    dump_metrics([metric("C11b3","trainfit-only",r["arm"],"joint",r["flip_right"],"fraction","panel.csv")
                  for r in report if r["product"]=="all"])
    save("summary.json",dict(parents=parents(),selected=accepted[0][:2] if accepted else None,
        choice=accepted[0] if accepted else None,passed=bool(accepted),hashes=len(hashes),
        definition="Correct on AB and BA separately after reversing the input order. Four calls per question."))
if __name__=="__main__":
    main()

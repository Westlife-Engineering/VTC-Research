"""OO01a. Report both the strict contract and a single optional final period."""
from common import save
from retake.score import observed,evaluate
from scorecard import parents,table,dump_metrics,metric


def main():
    ids = parents()
    variants = []
    for period in (False,True):
        m,rows,audit = observed(ids,period)
        scores = evaluate(m,rows)
        variants.append(scores)
        for name,out in zip(("answers","mask","work","moves","joint","replay"),scores,strict=True):
            table(("" if period else "strict_")+name+".csv",out)
    changes = []
    for k in (0,1):
        for a,b in zip(variants[0][k],variants[1][k],strict=True):
            if b["counting"]!="edits" or b["condition"]!="all":
                continue
            changes.append(dict(model=m,arm=a["arm"],task=a.get("task","occlusion"),n=a["n"],
                invalid_before=a.get("bad",a.get("invalid")),invalid_after=b.get("bad",b.get("invalid")),
                hit_before=a.get("correct",a.get("located")),hit_after=b.get("correct",b.get("located"))))
    table("relax.csv",changes)
    dump_metrics([metric("selective retake period "+m,"trainfit",p["arm"],"joint correct",p["all_three"],"count","joint.csv")
                  for p in variants[1][4] if p["counting"]=="edits" and p["condition"]=="all"])
    save("summary.json",dict(inputs=ids,n=len(rows),model=m,**audit))


if __name__=="__main__":
    main()

"""PF00. Freeze the three product folds and recover same-word, opposite-photo signals from OF."""
from collections import defaultdict
from itertools import product
from amend.panel import SETS,queries,select
from amend.score import join
from attributelearn.geometry import analyze,whole,SPLITS,AXES
from common import save,sha,parent_file
from locofields.freeze import dump
from scorecard import parents,read,table


def main():
    ids = parents()
    truth = select(read(ids[0])["inputs"][0])
    q = {r["ticket"]:r for r in queries(ids[0])}
    assert len(q)==len(truth)==72
    assert len(set(c for group in SPLITS for c in group))==6 and all(len(g)==2 for g in SPLITS)
    rows = []
    for x in truth:
        t = x["ticket"]
        c = x["category"]
        split, = [i for i,g in enumerate(SPLITS) if c in g]
        assert q[t]["category"]==c and q[t]["sha256"]==x["image"]
        rows.append(dict(ticket=t,category=c,fold=split,code=2*x["defect"]+x["where"],rep=x["order"],digest=x["image"]))
    assert len({z["digest"] for z in rows})==72
    for c in SETS:
        assert {(r["code"],r["rep"]) for r in rows if r["category"]==c}==set(product(range(4),range(3)))
    stats,answers = [],[]
    for i in (0,1):
        m,records,_ = join([ids[0],*ids[1+2*i:3+2*i]])
        assert m==("3B","7B")[i]
        for a,c in product(("full","mean","detail","peak","blind"),SETS):
            d = {(code,j):z[a] for p,j,code,z,area in records if p==c}
            assert len(d)==12
            answers.append(dict(model=m,arm=a,category=c,**whole(d)))
            for axis in AXES:
                g,_ = analyze(d,axis)
                stats.append(dict(model=m,arm=a,category=c,axis=axis,**g))
    table("geometry.csv",stats)
    table("reports.csv",answers)
    save("summary.json",dict(inputs=ids,n=len(rows),folds=SPLITS,rows=dump("folds",rows),
                        image_count=len(rows),source=sha(parent_file(ids[0],"labels.jsonl").read_bytes())))


if __name__=="__main__":
    main()

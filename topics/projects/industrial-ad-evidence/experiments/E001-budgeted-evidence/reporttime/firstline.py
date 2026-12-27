"""PJ01a. Additional post-hoc endpoint, requiring a completed first statement."""
from collections import defaultdict,Counter
import re

from common import parent_file,read_jsonl,save
from reporttime.design import CONDITIONS
from scorecard import parents,read,table
from unprompted.rubric import SIDE,classify

def first(c,z):
    m=re.search(r"[.!?\n]",z["raw"])
    if m:
        return classify(c,"where",z["raw"][:m.start()])
    return classify(c,"where",z["raw"],z["stop"])

def main():
    ids=parents()
    h=read(ids[0])
    assert read(ids[1])["inputs"][0]==ids[0] and h["mode"]=="control"
    labels=read_jsonl(parent_file(read(h["inputs"][0])["inputs"][0],"labels.jsonl"))
    gold={r["ticket"]:r for r in labels if r["order"]==0}
    rows=read_jsonl(parent_file(ids[0],"outputs.jsonl"))
    assert len(rows)==24 and {r["ticket"] for r in rows}==set(gold)
    out,moves=[],[]
    for arm in ("full","mean"):
        audit={}
        for k in CONDITIONS:
            x=defaultdict(list)
            for r in rows:
                t=gold[r["ticket"]]
                assert t["image"]==r["sha256"]
                z=r["arms"][arm]["answers"][k]
                j=0 if t["axis"]=="x" else 2
                a,b=z["scores"][j:j+2]
                code=first(t["category"],z)
                x[t["category"],t["defect"]].append((code==t["where"],(b-a)*(2*t["where"]-1),code,z["tokens"][0] in h["tokens"][j:j+2]))
            assert len(x)==12 and all(len(pair)==2 for pair in x.values())
            audit[k]=x
            u=sum(x.values(),[])
            out.append(dict(arm=arm,key=k,n=len(u),complete_hit=sum(t[0] for t in u),
                pairs=sum(a[0] and b[0] for a,b in x.values()),incomplete=sum(t[2]==-4 for t in u),
                first_axis_word=sum(t[3] for t in u),wrong=sum(not t[0] and t[2]>=0 for t in u)))
        for a,b in (("now","long"),("now","gap"),("early","late"),("off","late"),("off","long"),("late","stem")):
            x,y=audit[a],audit[b]
            d={key:sum(t[1] for t in y[key])/2-sum(t[1] for t in x[key])/2 for key in x}
            uv=[(p[0],q[0]) for key in x for p,q in zip(x[key],y[key],strict=True)]
            moves.append(dict(arm=arm,src=a,dst=b,gain=sum(not i and j for i,j in uv),
                         loss=sum(i and not j for i,j in uv),pairs=len(d),increase=sum(v>0 for v in d.values()),
                         decrease=sum(v<0 for v in d.values()),delta=sum(d.values())/len(d)))
    table("line.csv",out)
    table("pairs.csv",moves)
    save("summary.json",dict(inputs=ids,rows=out,moves=moves))
if __name__=="__main__":
    main()

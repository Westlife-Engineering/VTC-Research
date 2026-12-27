"""Independent counting of equal-budget comparisons, checking that no label order changes."""
from collections import Counter
from itertools import product
from csv import DictReader
import numpy as np
from scorecard import parents,read,table
from common import save,parent_file,read_jsonl


def main():
    score,first,second=parents()[:3]
    cfg=read(score)
    assert [first,second]==cfg["inputs"][:2]
    mode="moved" if "moved" in cfg else "bound"
    allrows=read_jsonl(parent_file(first,"events.jsonl"))+read_jsonl(parent_file(second,"events.jsonl"))
    assert len(allrows)==96
    assert len(set((r["id"],r["s"],r["k"]) for r in allrows))==96
    tally=Counter()
    for row in allrows:
        assert [sorted(s) for s in row["picked"]]==row["sites"]
        s,k=row["s"],row["k"]
        truth=dict(dot=-s,line=s,red=k,blue=-k)
        for arm,obs in row["arms"].items():
            for h in ("m","p"):
                def choose(w):
                    ok=obs[w+"."+h]["logits"]
                    side=int((truth[w]>0)!=(h=="p"))
                    return ok[side]>ok[1-side]
                for w,c in product(("dot","line"),("blue","red")):
                    tally[arm,int(truth[w]!=truth[c])]+=int(choose(w) and choose(c))
    for c in (0,1):
        for m,a,b in (("copy","first","second"),("background_mean","drop_corner","drop_edge")):
            if (a,c) in tally and (b,c) in tally:
                tally[m,c]=(tally[a,c]+tally[b,c])/2
    checked=0
    for row in DictReader(parent_file(score,mode+"-quality.csv").open()):
        key=row["arm"],int(row["conflict"])
        if key in tally:
            assert tally[key]==float(row["pairs"])
            checked+=1
    assert len(tally)==checked
    details=[]
    for row in DictReader(parent_file(score,mode+"-contrast.csv").open()):
        a,b,c=row["arm"],row["base"],int(row["conflict"])
        if (a,c) in tally and (b,c) in tally:
            assert (float(row["gain"])-float(row["loss"]))==tally[a,c]-tally[b,c]
            assert float(row["conserved"])+float(row["gain"])==tally[a,c]
            details.append(row)
    # Paired attribute choices, holding the other colour or shape assignment fixed.
    rows={}
    for r in allrows:
        for arm,obs in r["arms"].items():
            for h in ("p","m"):
                for w in ("line","dot","red","blue"):
                    sh=w in ("line","dot")
                    t,c=(r["s"],r["k"]) if sh else (r["k"],r["s"])
                    key=arm,("shape" if sh else "colour"),r["id"],h,w,t
                    z=obs[w+"."+h]["logits"]
                    left=(z[0]-z[1])*(1 if h=="p" else -1)
                    rows.setdefault(key,{})[c]=left
    counts=Counter()
    for k,v in rows.items():
        counts[k[:2]]+=int(v[1]*v[-1]<0)
    for row in DictReader(parent_file(score,mode+"-reverse-task.csv").open()):
        k=row["arm"],row["task"]
        if k in counts:
            assert np.isclose(float(row["flip"]),counts[k]/192)
    save("summary.json",dict(inputs=parents(),counts=checked,paired=len(details),flips=len(counts),n=len(allrows)))


if __name__=="__main__":
    main()

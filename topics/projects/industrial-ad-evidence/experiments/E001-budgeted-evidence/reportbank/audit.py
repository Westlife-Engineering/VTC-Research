"""PM02a. Post-hoc restrictions on common valid frames and phrasing, keeping all reports as primary."""
import re
from common import save
from reportbank.single_score import collect
from scorecard import parents,read,table


def clean(text):
    return bool(text) and not re.search(r"\b(top|bottom|left|right|upper|lower|cent(?:er|re)|middle|edge|corner)\b",text,re.I)


def compare(rows):
    checks = []
    for a,b in (("MMM","MMF"),("FFF","FFM"),("FMM","FMF"),("MFM","MFF"),
                ("KKK","KKF"),("FFF","FFK"),("FFF","FFO"),("OOO","OOF")):
        all_rows = [(x[a],x[b]) for c,x,r in rows]
        assert all(s["label"] and s["label"]==t["label"] for s,t in all_rows)
        common = [(s,t) for s,t in all_rows if s["valid"] and t["valid"]]
        no_pos = [(s,t) for s,t in common if clean(t["label"])]
        short = [(s,t) for s,t in no_pos if 3<=len(t["label"].split())<=8]
        for name,g in (("all",all_rows),("common",common),("no_position",no_pos),("also_length",short)):
            checks.append(dict(source=a,target=b,subset=name,n=len(g),
                from_invalid=sum(t["valid"]>s["valid"] for s,t in g),
                to_invalid=sum(s["valid"]>t["valid"] for s,t in g),
                before=sum(s["hit"] for s,t in g),after=sum(t["hit"] for s,t in g),
                gained=sum(t["hit"]>s["hit"] for s,t in g),lost=sum(s["hit"]>t["hit"] for s,t in g),
                distinct=len({t["box"] for s,t in g if t["valid"]})))
    return checks


if __name__=="__main__":
    ids = parents()
    origin = read(ids[0])["inputs"][:5]
    assert origin==ids[1:6]
    entries = compare(collect(origin))
    table("format.csv",entries)
    save("summary.json",dict(inputs=ids,n=24,arms=len(entries)//4))

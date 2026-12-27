"""OF01a. Keep strict output scoring and allow exactly one adjacent final period as a second reading."""
from copy import deepcopy
import csv

from amend.design import parse,spec,desired,index
from amend.read import METHODS
from amend.score import EXTRA,TASKS,join,evaluate
from common import parent_file,save
from scorecard import dump_metrics,metric,parents,table,read


def strip_dot(raw):
    s = raw.strip()
    return s[:1] if len(s)==2 and s[1]=="." and s[0] in "ABCD" else raw


def analyze(m,data):
    # The same unmodified text-only answer dict is reused for several photographs.
    # Copy each occurrence independently, or stripping punctuation would affect later counts.
    relaxed = [deepcopy(row) for row in data]
    modes = []
    for arm in (*METHODS,*EXTRA):
        for task in TASKS:
            n = simple = rawhit = dot = added = valid = hits = caps = rawfirst = 0
            for c,j,code,z,area in relaxed:
                for k,a in z[arm].items():
                    if not k.startswith(task):
                        continue
                    n += 1
                    before = parse(k,a)
                    goal = desired(k,code)
                    rawhit += int(before==goal)
                    simple += int(before>=0)
                    raw = a["raw"]
                    a["raw"] = strip_dot(raw)
                    after = parse(k,a)
                    dot += int(after>=0 and before<0)
                    added += int(after==goal and before<0)
                    valid += int(after>=0)
                    hits += int(after==goal)
                    caps += int(a["stop"]=="cap")
                    rawfirst += int(raw.strip().startswith("ABCD"[index(k,goal)]))
                    assert after==before or before<0
            assert simple+dot==valid and rawhit+added==hits
            modes.append(dict(model=m,arm=arm,task=task,n=n,letter=simple,letter_hits=rawhit,
                             period=dot,period_hits=added,valid=valid,hit=hits,cap=caps,first_character=rawfirst))
    return relaxed,modes


def main():
    ids = parents()
    m,rows,audit = join(ids)
    updated,modes = analyze(m,rows)
    a,b,c,d,e,report = evaluate(updated,m)
    assert read(ids[3])["inputs"][:3]==ids[:3]
    with parent_file(ids[3],"answers.csv").open() as f:
        strict = {(r["arm"],r["task"]):r for r in csv.DictReader(f) if r["group"]=="all"}
    loose = {(r["arm"],r["task"]):r for r in a if r["group"]=="all"}
    for row in modes:
        pair = (row["arm"],row["task"])
        for k,label in (("hit","letter_hits"),("valid","letter")):
            assert int(strict[pair][k])==row[label] and int(loose[pair][k])==row[k]
    for name,items in (("format",modes),("answers",a),("edits",b),("decisions",c),("signal",d),("moves",e)):
        table(name+".csv",items)
    dump_metrics([metric("amend "+m+" "+v["task"],"mmad",v["arm"],"correct allowing period",
                          v["hit"],"count","format.csv") for v in modes])
    save("summary.json",dict(inputs=ids,n=len(rows),model=m,checks=len(audit),top=sum(x["top_match"] for x in audit),
        peak_error=max(x["diff"] for x in audit),seed=2481,bootstrap=4096,change="Allow one adjacent final period"))


if __name__=="__main__":
    main()

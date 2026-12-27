"""PJ. Exact paired tests with distinct direction, omission and validity counters."""
from collections import defaultdict
from itertools import product
import re

from common import parent_file,read_jsonl,save
from reporttime.design import CONDITIONS,WORDS
from scorecard import parents,read,table
from unprompted.lock import jobs
from unprompted.rubric import classify

def location(raw):
    lines=[x.strip() for x in raw.strip().splitlines() if x.strip()]
    labels=[re.fullmatch(r"(Appearance|Review|Position):\s*(\S.*)",line,re.I) for line in lines]
    order=[m[1].lower() if m else None for m in labels]
    matches=[m[2] for m in labels if m and m[1].lower()=="position"]
    return (matches[0] if len(matches)==1 else ""),order

def grade(a,t,key,free):
    c=t["category"]
    truth=t["where"]
    raw,stop=a["raw"],a["stop"]
    field,order=location(raw) if free else (raw,[])
    expected=["appearance","review","position"]
    if key.startswith("first"):
        expected=expected[-1:]+expected[:2]
    score=classify(c,"where",field,stop)
    alltext=classify(c,"where",raw,stop)
    out=dict(pred=score,hit=int(score==truth),word=int(alltext==truth),correct_format=int(order==expected and stop=="eos"),
             label=int(bool(field)),length=len(a["tokens"]),cap=int(stop!="eos"))
    if not free:
        j=0 if t["axis"]=="x" else 2
        pair=a["scores"][j:j+2]
        out["margin"]=pair[truth]-pair[1-truth]
    return out

def aggregate(group,free,axis):
    pairs=defaultdict(list)
    for r,u in group:
        pairs[(r["category"],r["defect"])].append(u)
    assert all(len(v)==2 for v in pairs.values())
    g=[u for r,u in group]
    out=dict(axis=axis,n=len(g),pairs=len(pairs),hit=sum(u["hit"] for u in g),
             joint=sum(all(u["hit"] for u in v) for v in pairs.values()),
             wrong=sum(u["pred"]>=0 and not u["hit"] for u in g),
             absent=sum(u["pred"]==-1 for u in g),both=sum(u["pred"]==-2 for u in g),
             neg=sum(u["pred"]==-3 for u in g),cap=sum(u["cap"] for u in g),
             tokens=sum(u["length"] for u in g))
    assert out["n"]==sum(out[k] for k in ("hit","wrong","absent","both","neg","cap"))
    if free:
        out.update(whole=sum(u["word"] for u in g),position_label=sum(u["label"] for u in g),
                   format_ok=sum(u["correct_format"] for u in g))
    else:
        out.update(direction=sum(sum(u["margin"] for u in v)>0 for v in pairs.values()),
                   separation=sum(u["margin"] for u in g)/len(g),
                   both_prefer=sum(all(u["margin"]>0 for u in v) for v in pairs.values()))
    return out

def main():
    ids=parents()
    uid=ids[0]
    h=read(uid)
    assert h["mode"] in ("control","free") and h["words"]==list(WORDS)
    free=h["mode"]=="free"
    controls=h["inputs"]
    lock=controls[0]
    labels=read_jsonl(parent_file(read(lock)["inputs"][0],"labels.jsonl"))
    rows=jobs(lock)
    data=read_jsonl(parent_file(uid,"outputs.jsonl"))
    assert [r["ticket"] for r in data]==[r["ticket"] for r in rows]
    truth={r["ticket"]:r for r in labels if r["order"]==0}
    assert len(data)==len(truth)==len(set(r["ticket"] for r in data))==h["n"]==24
    assert {(r["category"],r["where"],r["defect"]) for r in truth.values()}==set(product(
           {r["category"] for r in truth.values()},(0,1),(0,1)))
    keys=[k+"_"+m for k in ("last","first") for m in ("all","off")] if free else list(CONDITIONS)
    tests=defaultdict(list)
    for d in data:
        t=truth[d["ticket"]]
        assert t["image"]==d["sha256"] and t["category"]==d["category"]
        for arm,n in (("full",196),("mean",49)):
            a=d["arms"][arm]
            assert a["k"]==n and list(a["answers"])==keys
            if not free:
                ab=a["answers"]
                assert ab["late"]["scores"]==ab["stem"]["scores"]
                assert ab["late"]["tokens"][0]==ab["stem"]["tokens"][0]
            for key,z in a["answers"].items():
                assert len(z["tokens"])<=h["cap"] and (z["tokens"][-1] in (151643,151645))==(z["stop"]=="eos")
                u=grade(z,t,key,free)
                if not free:
                    offset=0 if t["axis"]=="x" else 2
                    u["first"]=int(z["tokens"][0]==h["tokens"][offset+t["where"]])
                tests[arm,key].append((t,u))
    stats=[]
    for (arm,key),values in tests.items():
        for axis in ("all","x","y"):
            sub=[(t,u) for t,u in values if axis in ("all",t["axis"])]
            record=dict(arm=arm,key=key,**aggregate(sub,free,axis))
            if not free:
                record["first"]=sum(u["first"] for t,u in sub)
            stats.append(record)
            if axis=="all":print(record)
    table("answers.csv",stats)
    contrasts=[(("full",key),("mean",key)) for key in keys]
    changes=(("first_all","last_all"),("first_off","last_off"),("last_off","last_all"),("first_off","first_all")) if free else (
        ("now","long"),("now","gap"),("gap","long"),("now_off","now"),("early","late"),("off","late"),
        ("off","early"),("off","review"),("off","long"),("prefix","long"),("late","stem"))
    contrasts.extend(((a,b),(a,c)) for a in ("full","mean") for b,c in changes)
    moves=[]
    for src,dst in contrasts:
        g=[]
        for (t,u),(s,v) in zip(tests[src],tests[dst],strict=True):
            assert t==s
            g.append((u,v))
        moves.append(dict(src=".".join(src),dst=".".join(dst),n=len(g),
            gains=sum(v["hit"] and not u["hit"] for u,v in g),
            losses=sum(u["hit"] and not v["hit"] for u,v in g),
            different=sum(v["pred"]!=u["pred"] for u,v in g)))
    table("moves.csv",moves)
    save("summary.json",dict(inputs=ids,n=len(data),mode=h["mode"],allrows=[r for r in stats if r["axis"]=="all"]))

if __name__=="__main__":
    main()

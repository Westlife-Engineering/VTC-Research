"""OE00/01. Grade held task definitions and paired responses, never normalize invalid answers into hits."""
from collections import Counter,defaultdict
from pathlib import Path
import runpy
import sys

from common import expired,parent_file,read_jsonl,save,sha
from mqtqa.measure import change,order,outcome,coupled,rankchanges
from scorecard import dump_metrics,metric,parents,read,table
from slotqa.design import ALL,CAP,STATES,WORDS,panel,questions
from slotqa.measure import evaluate,gold,parse

KEYS=("count","upper","lower","fields","presence","above","action","reverse","both_actions","text_action",
    "text_reverse","consistent","correct_fields_wrong_action","wrong_fields_correct_action","format_errors",
    "updown","three","five","all6")
TARGETS=(("q64","q144"),("q64","q256"),("q144","q256"),("tail64","q64"),("reverse64","q64"),
         ("mean64","q64"),("q64","repeat256"),("repeat256","q256"),("q64","slice64"))


def grade(x,suite,labels,blind,ctrl,methods):
    counts=[];flips=[];detailed=[];paired=[];summary=[];ranked=[];outcomes={}
    for arm in (*methods,"blind"):
        sub=[];coll=defaultdict(list)
        for r in x:
            ticket=r["ticket"]
            y=labels[ticket]
            answers=r["arms"][arm]["answers"] if arm!="blind" else blind
            state,pred,flags=evaluate(answers,y["slots"],ctrl)
            assert set(answers)==set(questions())
            scores=outcome(answers,y["slots"])
            flags.update(updown=flags["fields"]*flags["above"],three=flags["fields"]*flags["count"],
                five=flags["fields"]*flags["above"]*flags["both_actions"],
                all6=flags["fields"]*flags["above"]*flags["both_actions"]*flags["count"])
            for k,q in scores.items():
                coll[k].append(q)
                ranked.append(dict(suite=suite,ticket=ticket,method=arm,task=k,truth=gold(y["slots"])[k],**q))
            f=dict(suite=suite,method=arm,**y,state=state,semantic="".join(pred[k] for k in questions()),**flags)
            detailed.append(f)
            sub.append(dict(**y,method=arm,answer=answers,flags=flags))
        outcomes[arm]=sub
        for k,answers in coll.items():
            summary.append(dict(suite=suite,method=arm,task=k,n=len(answers),
                **{name:sum(q[name] for q in answers) for name in ("correct","cand","soft","parsed","cap","teacher")},
                histogram=" ".join(f"{a}={n}" for a,n in sorted(Counter(q["semantic"] for q in answers).items()))))
        for label in ("all",*STATES):
            cases=[w for w in sub if label=="all" or w["slots"]==label]
            counts.append(dict(suite=suite,group=label,method=arm,n=len(cases),
                  **{k:sum(u["flags"][k] for u in cases) for k in KEYS}))
        paired.extend(dict(suite=suite,**w) for w in order(sub,arm))
    pairs=[];transitions=[]
    for a,b in TARGETS:
        if a not in outcomes or b not in outcomes:
            continue
        transitions.extend(dict(suite=suite,a=a,b=b,**w) for w in rankchanges(outcomes[a],outcomes[b]))
        for target in ("upper","lower","fields","above","action","reverse","both_actions"):
            pairs.extend(dict(suite=suite,a=a,b=b,**w) for w in coupled(outcomes[a],outcomes[b],target))
        for key in KEYS[:-4]:
            if key=="format_errors":
                continue
            u,v=([z["flags"][key] for z in outcomes[arm]] for arm in (a,b))
            flips.append(dict(suite=suite,a=a,b=b,task=key,n=len(u),**change(u,v)))
    return dict(transitions=transitions,coupling=pairs,counts=counts,flips=flips,details=detailed,order=paired,questions=summary,outputs=ranked)


def collect(run,asset,oc):
    h=read(run)
    raw=read_jsonl(parent_file(run,"read.jsonl"))
    ctrl,blind=(read(run,q+".json") for q in ("records","blind"))
    assert h["inputs"][:2]==[asset,oc] and len(h["checks"])==9 and tuple(h["words"])==WORDS
    assert h["questions"]==questions() and h["cap"]==CAP and set(ctrl)==set(ALL)
    assert len(raw)==h["n"]
    sigs=[]
    for r in raw:
        for k in (64,144):
            info=r["diffs"][str(k)]
            a=r["arms"]["q"+str(k)]
            b=r["arms"].get("slice"+str(k))
            if b is not None:
                assert info["exact"]==(a["hash"]==b["hash"])
            dt=None if b is None else sum(a["answers"][q]["tokens"]==b["answers"][q]["tokens"] for q in questions())
            sigs.append(dict(ticket=r["ticket"],k=k,**info,compared_qa=6 if b else 0,identical_qa=dt))
    return h,raw,ctrl,blind,sigs


def main():
    ids=parents()
    phase,=sys.argv[1:]
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_mqtqa.py"))
    for k,f in tests.items():
        if k.startswith("test_"):
            f()
    asset,oc,lab=ids[:3]
    p=parent_file(lab,"labels.jsonl")
    assert read(lab)["inputs"][0]==oc and sha(p.read_bytes())==read(lab)["labels"]
    labels={r["ticket"]:r for r in read_jsonl(p)}
    reference=panel(oc)
    checks=[];natives=[];sets={}
    used=ids[3:4] if phase=="pilot" else ids[3:5]
    assert phase in ("pilot","all")
    for j,u in enumerate(used):
        h,raw,r,b,s=collect(u,asset,oc)
        if j:
            assert ctrl==r and blind==b and methods==h["arms"]
        ctrl,blind,methods=r,b,h["arms"]
        assert h["part"]==("pilot" if j==0 else "rest")
        assert [x["ticket"] for x in raw]==[x["ticket"] for x in reference
                          if (x["ticket"] in read(asset)["pilot"])==(j==0)]
        sets[h["part"]]=raw
        natives+=h["checks"]
        checks+=s
    if phase=="all":
        by={r["ticket"]:r for raw in sets.values() for r in raw}
        assert len(by)==60 and all(by[r["ticket"]]["sha256"]==r["sha256"] for r in reference)
        sets["all"]=[by[r["ticket"]] for r in reference]
    if phase=="all" and all("slice64" in r["arms"] for r in sets["all"]):
        methods=[*methods,"slice64"]
    data=defaultdict(list)
    for subset,x in sets.items():
        expired()
        for k,s in grade(x,subset,labels,blind,ctrl,methods).items():
            data[k].extend(s)
    data["language"]=[dict(slots=q,truth=gold(q)["action"],**{k:parse(k,ctrl[q][k]) for k in ("action","reverse")}) for q in STATES]
    data["prefix"]=checks
    if phase=="all":
        import csv
        prior=ids[5]
        p=read(prior)
        assert p["inputs"]==ids[:4] and p["phase"]=="pilot"
        for name in ("counts","questions","order","details","outputs","flips"):
            with parent_file(prior,name+".csv").open(newline="") as fi:
                expected=list(csv.DictReader(fi))
            got=[{k:str(v) for k,v in r.items()} for r in data[name]
                 if r["suite"]=="pilot" and "slice64" not in r.values()]
            assert got==expected,(name,len(expected),len(got))
    for name,rows in data.items():
        table(name+".csv",rows)
    dump_metrics([metric("mqt.slots","mmad",x["method"],k,x[k],"bottles","counts.csv") for x in data["counts"]
        if x["group"]=="all" and x["suite"]==phase for k in ("fields","above","both_actions","count")])
    save("summary.json",dict(inputs=ids,tests=True,phase=phase,n=len(sets[phase]),native=len(natives),
          max_logit=max(q["diff"] for q in natives),exact=sum(r["exact"] for r in checks),
          max_prefix=max(r["max"] for r in checks),suffix_compared=sum(r["compared_qa"] for r in checks),
          suffix_match=sum(r["identical_qa"] or 0 for r in checks),methods=methods))


if __name__=="__main__":
    main()

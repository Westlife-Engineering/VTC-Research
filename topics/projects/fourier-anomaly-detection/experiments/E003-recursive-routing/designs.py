"""Write small reproducible comparison configurations. Does not schedule or score anything."""
from __future__ import annotations
import json
from pathlib import Path
from paired import design

OUTPUTS=["summary.json","details.json","cases.jsonl","audit.json"]
HERE=Path(__file__).resolve().parent
P="P61-160510"
M="merger-only"
FULL="Full"
AP="AP192"
LOW="X_RO_2_LR"
ACTIONS=["X_RO_2_FO",LOW,"A5_side_3","X_OO_8_FR","X_OO_8_FO"]
ENDPOINTS=["A","calibration"]


def write(name,obj):
    path=HERE/"configs"/(name+".json")
    if path.exists():
        assert json.loads(path.read_text())==obj,name
        return
    with path.open("x") as out:
        json.dump(obj,out,ensure_ascii=False,indent=2)
        out.write("\n")


def study(name,parents,decision,program,code,outputs=OUTPUTS,kind="analysis",amount=500_000_000,**kwargs):
    write(name,dict(name=name,kind=kind,program=program,parents=parents,pred=parents,
                    samples=ENDPOINTS,code=code,outputs=outputs,decision=decision,reserve_bytes=amount,**kwargs))


def paired(name,parents,decision,pairs,factorials=None,arms=None,timing=None,k=192,
           allow=True,amount=2_000_000_000):
    pairs=[list(x) for x in dict.fromkeys(tuple(q) for q in pairs)]
    if arms is None:
        arms=list(dict.fromkeys(s for pair in pairs for s in pair))
    budgets={s:0 if s==FULL or s.startswith("resize") else k for s in arms}
    obj=dict(arms=arms,pairs=pairs,factorials=factorials or {},budgets=budgets)
    tags=[]
    if timing:
        tag,methods=timing
        tags.append(tag)
        obj["timed_arms"]=methods
    design(obj)
    write(name+"_design",obj)
    write(name,dict(name=name,kind="score-only",program="paired.py",parents=parents+tags,pred=parents,
                    timing=tags,samples=ENDPOINTS+(["latency_A"] if tags else []),
                    code=["STATS.md","test_paired.py"],outputs=OUTPUTS,decision=decision,
                    reserve_bytes=amount,allow_extra=allow,design=f"configs/{name}_design.json"))


def basics():
    d="records/R01.md"; d2="records/R02.md"
    r01=json.loads((HERE/"configs/R01.json").read_text())["arms"]
    pairs=[("ag",a) for a in ["af","fg","ff","mean","A192","uniform",P,M,FULL,AP]]
    pairs+=[("af","ff"),("fg","ff"),(P,M),(M,P),(P,FULL),(M,FULL),(AP,P)]
    pairs+=[(a,P) for a in ["af","fg","ff","mean","A192","uniform"]]
    pairs+=[(a,z) for a in ACTIONS for z in (P,M)]
    pairs+=[(p,LOW) for p in (P,M)]
    paired("S01",["R01"],d,pairs,dict(risk_update=["ff","af","fg","ag"]),r01,allow=False)
    study("D01s",["R01"],d,"shuffle_risk.py",["minimal.py","test_shuffle_risk.py","SHUFFLE.md"],
          outputs=["shuffle.json","summary.json"],amount=20_000_000,seed=42)
    paired("S01s",["R01","R01s"],d,[("ag","shuffle"),("shuffle","fg"),("shuffle",P)])
    study("O02",["R01"],d2,"offsets.py",["paired.py","test_offsets.py","OFFSETS.md"])
    study("G02",["R01"],d2,"gate_replay.py",["paired.py","test_gate_replay.py","GATES.md"],
          outputs=["predictions.jsonl","summary.json","audit.json","groups.jsonl","actions.jsonl"],kind="replay",amount=2_000_000_000)
    p2=[(prefix+"_"+arm,parent) for prefix,parent in [("p",P),("m",M)]
        for arm in ["lf","ll","ur","ub","bu","bb"]]
    for field in ("no8","no16","no24","8","16","24","m"):
        a="z_"+field
        b=M if field=="m" else "r_"+field
        p2.extend([(a,P),(b,P),(b,a)])
        if b!=M:
            p2.append((b,M))
    for mode in ("r","z"):
        for keep in ("","no"):
            p2.extend((f"{mode}_{keep}{x}",f"{mode}_{keep}{y}") for x,y in [(8,16),(8,24),(16,24)])
    paired("S02",["R01","G02"],d2,p2)


if __name__=="__main__":
    basics()

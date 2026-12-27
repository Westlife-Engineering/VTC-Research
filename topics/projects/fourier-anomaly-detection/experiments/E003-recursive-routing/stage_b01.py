"""Named follow-up designs for the first retrospective research batch."""
from pathlib import Path
import sys
from configure import timer
from control import E,R,get,sha
from designs import study,paired,write,FULL,P,M,AP,ACTIONS
from verify_run import state_for

BGS={"p":P,"m":M,"h":"r_no24","s":"r_16"}
LF,LL,SIDE,UR,UB=ACTIONS
REPLAY=["predictions.jsonl","summary.json","audit.json","groups.jsonl","actions.jsonl"]


def impact(score,*,risk=False):
    base=get(E/("configs/I01.json" if risk else "configs/I02.json"))
    inputs=get(E/f"configs/{score}.json")["pred"]
    tag="I"+score[1:]
    write(tag,dict(base,name=tag,parents=[score]+inputs,pred=inputs,score=score))


def r06():
    d="records/R06.md"
    study("G06",["R01"],d,"binary_gate.py",
          ["paired.py","gate_replay.py","GATES.md","test_gate_replay.py","test_binary_gate.py","BINARY.md"],
          outputs=REPLAY,kind="replay",amount=2_000_000_000)
    pairs=[];facts={}
    for bg,parent in BGS.items():
        left=(bg+"_lf" if bg in ("p","m") else "b6_"+bg+"_l")
        high="b6_"+bg+"_u"
        gate="b6_"+bg+"_bin"
        facts["delete_L_H_"+bg]=[parent,left,high,gate]
        pairs += [(a,parent) for a in (left,high,gate)]
        pairs += [(gate,o) for o in (left,high,LF,UB,P,M,"ag")]
        if bg!="p":
            pairs.append((gate,"b6_p_bin"))
        if bg=="s":
            pairs.append((gate,"b6_h_bin"))
        if bg in ("h","s"):
            pairs.extend((a,P) for a in (left,high))
    pairs.extend([("b6_p_bin","b6_p_swap"),("b6_p_swap",P)])
    paired("S06",["R01","G02","G06"],d,pairs,facts)
    impact("S06",risk=True)



def r07():
    d="records/R07.md"
    tags=["R01","G06","G07"]
    study("G07",tags[:-1],d,"switches.py",
          ["paired.py","gate_replay.py","test_switches.py","BINARY.md"],
          outputs=["predictions.jsonl","summary.json","audit.json"],kind="replay",amount=600_000_000)
    pairs=[];facts={}
    matches=[]
    for bg in [*BGS,"sat"]:
        g=f"g7_{bg}_rank"
        b=f"b6_{bg}_bin" if bg!="sat" else "g7_sat_act"
        pairs.extend((g,x) for x in [b,"ag","fg","A192",P,M])
        if bg=="sat":
            pairs.extend((b,x) for x in [LF,UB,P,M,"ag"])
        if bg in ("p","m","sat"):
            for n,lo,hi in [(b,LF,UB),(g,"fg","A192")]:
                matches.append(dict(gate=n,low=lo,high=hi,ref=lo,branch_high=["H"]))
    for a,b in [("p","m"),("h","s"),("p","sat"),("m","sat")]:
        def act(x):
            return f"b6_{x}_bin" if x!="sat" else "g7_sat_act"
        def rank(x):
            return f"g7_{x}_rank"
        pairs.extend([(act(a),act(b)),(rank(a),rank(b))])
        facts[f"source_{a}_{b}_action"]=[act(b),act(a),rank(b),rank(a)]
    paired("S07",tags,d,pairs,facts)
    impact("S07",risk=True)
    study("M07",tags,d,"match_gate.py",["paired.py","test_match_gate.py","MATCH.md"],
          outputs=["summary.json","strata.csv","permutations.csv","audit.json"],
          amount=200_000_000,seed=42,comparisons=matches)


def scales(tag):
    root,_,st=state_for(tag)
    assert st["status"]=="verified"
    assert sha(root/"summary.json")==get(root/"review.json")["details"]["time_summary"]
    return get(root/"summary.json")["scale"]


def t01(tag="T00c",priority=None):
    refs=scales(tag)
    resize=sorted({v["chosen"] for v in refs.values()}-{FULL})
    d="records/T01.md"
    arms=[FULL,P,M,AP,"ag","fg","A192","mean","uniform"]+resize
    selection=state_for(tag)[1]["config"]
    if priority is None:
        priority=selection.get("device_priority")
    quality={arm:"V00" if arm in resize else "R01" for arm in arms}
    tags=list(dict.fromkeys(quality.values()))
    timer("T01",tags+[tag],arms,d,pool="latency_A",quality=quality,
          scales={a:tag for a in refs},device_priority=priority,
          rejected_devices=selection.get("rejected_devices",[]))
    pairs=[(a,b) for a in arms for b in (FULL,P,M) if a!=b]
    pairs.extend(("ag",b) for b in arms if b!="ag")
    pairs.extend((a,b) for b in resize for a in (P,M,AP,"A192"))
    paired("ST01",tags,d,pairs,arms=arms,timing=("T01",arms))


if __name__=="__main__":
    for job in sys.argv[1:]:
        dict(R06=r06,R07=r07,T01=t01)[job]()

"""Follow up C08 with symmetric action substitutions and the tail control."""
from designs import study,paired,write,P,M
from stage_b01 import impact
from low_action import ARMS,BACKGROUNDS,LOWS,HIGHS,which
from control import E,get
import sys


def r11():
    tags=["R01","G06","G07"]
    d="records/R11.md"
    study("G11",tags,d,"low_action.py",
          ["paired.py","switches.py","gate_replay.py","binary_inputs.py","test_low_action.py","stage_r11.py",
           "test_switches.py","BINARY.md"],outputs=["predictions.jsonl","summary.json","audit.json"],
          kind="replay",amount=1_100_000_000,arms=list(ARMS))
    comparisons=[];facts={}
    for b in BACKGROUNDS:
        def arm(l,h):
            return which(b,l,h)
        base=arm("lf","ub")
        for h,high in HIGHS.items():
            for l,low in LOWS.items():
                a=arm(l,h)
                comparisons.extend((a,t) for t in (base,P,M,"uniform",low,high) if a!=t)
                if h=="a":
                    comparisons.append((a,arm(l,"ub")))
                if l!="lf":
                    comparisons.append((a,arm("lf",h)))
                if l=="fg":
                    comparisons.append((a,arm("ff",h)))
                if b=="s":
                    comparisons.append((a,which("p",l,h)))
        for x,y in [("ff","fg"),("u","lf")]:
            facts[f"{b}_{x}_to_{y}_a_to_ub"]=[arm(x,"a"),arm(y,"a"),arm(x,"ub"),arm(y,"ub")]
    paired("S11",tags+["G11"],d,comparisons,facts)
    impact("S11",risk=True)


def c11():
    c=get(E/"configs/C08.json")["comparisons"][0]
    assert c["gate"]=="b6_p_bin"
    write("C11",dict(name="C11",kind="analysis",program="tail_match.py",
          parents=["R01","G06","C08"],pred=["R01","G06"],samples=["A","calibration"],seed=42,
          decision="records/C11.md",comparisons=[c],code=["gate_cross.py","match_gate.py","paired.py",
          "test_tail_match.py","TAIL_MATCH.md","results/S06/pairs.csv"],
          outputs=["summary.json","details.json","cases.jsonl","audit.json"],reserve_bytes=100_000_000))


if __name__=="__main__":
    for item in sys.argv[1:]:
        {"r11":r11,"c11":c11}[item]()

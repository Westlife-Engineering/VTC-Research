"""R32 gate and direct comparisons, including original and no-merger contexts."""
import spatial_gate as s
from control import E,get
from designs import write,paired,M,P
from stage_b01 import impact


def design():
    pairs=[];facts={}
    for h,base in s.BASES.items():
        arms={m:f"r32_{m}_{h}" for m in s.MODES}
        no8=f"r30_no8_nom_{h}"
        for m,a in arms.items():
            pairs.extend((a,r) for r in (base,"b6_p_bin",P,M,"ag","A192",no8))
            if h=="j":pairs.append((a,f"r32_{m}_ub"))
        for current,prev in (("move_pair","move8"),("move_pair","move_m"),("middle","move_m"),
                             ("middle_move8","middle"),("middle_move8","move8"),
                             ("middle_peaks","middle"),("middle_peaks","peaks"),("peaks","move8")):
            pairs.append((arms[current],arms[prev]))
        facts[h+"_move8_merger"]=[base,arms["move8"],arms["move_m"],arms["move_pair"]]
        facts[h+"_middle_move8"]=[base,arms["middle"],arms["move8"],arms["middle_move8"]]
        facts[h+"_middle_peaks"]=[base,arms["middle"],arms["peaks"],arms["middle_peaks"]]
    for m in s.MODES:
        facts[m+"_action"]=[s.BASES["ub"],f"r32_{m}_ub",s.BASES["j"],f"r32_{m}_j"]
    return pairs,facts


def build():
    src=get(E/"configs/G30.json")
    decision="records/R32.md"
    write("G32",dict(src,name="G32",decision=decision,program="spatial_gate.py",arms=s.ARMS,
          parents=s.PARENTS,pred=s.PRED,outputs=s.OUTPUTS,
          code=src["code"]+["configs/G30.json","stage_spatial_gate.py","test_spatial_gate.py","tables.py","records/R30.md"]))
    pairs,facts=design()
    paired("S32",["R01","G06","G17","G18","G30","G32"],decision,pairs,facts,amount=2300000000)
    impact("S32",risk=True)


if __name__=="__main__":build()

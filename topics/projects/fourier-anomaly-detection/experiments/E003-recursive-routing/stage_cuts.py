from two_cuts import PARENTS,ARMS,dm
from designs import study,paired,P,M
from stage_b01 import impact


def build():
    d="records/R18.md"
    study("G18",PARENTS,d,"two_cuts.py",[*dm.CODE,"dual_memory.py","simple_gate.py",
          "reference_gate.py","support_pairs.py","map_store.py","stage_cuts.py"],
          outputs=["predictions.jsonl","summary.json","audit.json"],kind="replay",
          amount=550000000,arms=list(ARMS))
    pairs=[];facts={}
    for b in ("p","s"):
        base=f"b6_{b}_bin";inter=f"e17_{b}_no_mean"
        for h,old in (("j",f"m15_{b}_lf_j"),("a",f"l11_{b}_lf_a")):
            new=f"c18_{b}_{h}"
            facts[f"{b}_{h}"]=[base,inter,old,new]
            pairs.extend((new,t) for t in (base,inter,old,P,M,"b6_p_bin"))
            if b=="s":pairs.append((new,"c18_p_"+h))
        pairs.append((f"c18_{b}_j",f"c18_{b}_a"))
    paired("S18",PARENTS+["G18"],d,pairs,facts)
    impact("S18",risk=True)


if __name__=="__main__":
    build()

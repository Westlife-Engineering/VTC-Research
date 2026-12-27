"""The R14 two-by-two controls are declared before action scoring."""
from compact_cross import CAPS,CODES,ARMS,PARENTS
from designs import write,paired,P,M
from stage_b01 import impact


def build():
    d="records/R14.md"
    write("G14",dict(name="G14",kind="replay",program="compact_cross.py",decision=d,
                     parents=PARENTS,pred=["R01","G06"],arms=ARMS,samples=["support","A","calibration"],
                     code=["stage_cross.py","compact_gate.py","test_compact_gate.py","COMPACT_GATE.md",
                           "compact_action.py","frontend.py","minimal.py","route_arms.py","refs.py","reduced.py",
                           "reference_gate.py","support_pairs.py","binary_gate.py","binary_inputs.py","switches.py",
                           "paired.py","map_store.py","gate_replay.py"],
                     outputs=["summary.json","predictions.jsonl","audit.json","fits.json"],reserve_bytes=1500000000))
    base="b6_p_bin";pairs=[];facts={}
    for c in CAPS:
        orig,ms,ss,low,complete=[f"r14_r{c}_{k}" for k in CODES]
        tap=f"r09_r{c}_loo"
        facts[f"gate_action_{c}"]=[base,ss,low,complete]
        facts[f"merger_middle_{c}"]=[orig,ms,tap,complete]
        pairs.extend((a,b) for a in (orig,ms,ss,low,complete) for b in (base,P,M))
        pairs.extend((complete,b) for b in (low,ss,tap,ms,orig,"b6_m_bin",f"merger_random_{c}"))
        pairs.extend([(tap,orig),(ms,orig),(ss,tap),(ss,orig),(tap,base),(ms,low)])
    pairs.extend((f"r14_r8_{k}",f"r14_r16_{k}") for k in CODES)
    paired("S14",["R01","G06","R03","G09","G14"],d,pairs,facts)
    impact("S14",risk=True)


if __name__=="__main__":
    build()

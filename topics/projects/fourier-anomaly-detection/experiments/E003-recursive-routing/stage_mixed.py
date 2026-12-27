"""R21 intervention declarations. No timing or candidate selection."""
from designs import write, paired, P, M
from stage_b01 import impact
import mixed_actions as ma


def build():
    d="records/R21.md"
    write("G21",dict(name="G21",kind="replay",program="mixed_actions.py",arms=ma.ARMS,
                     decision=d,parents=ma.PARENTS,pred=ma.PARENTS,samples=["A","calibration"],
                     outputs=["predictions.jsonl","summary.json","audit.json"],reserve_bytes=1_000_000_000,
                     code=["stage_mixed.py","binary_inputs.py","switches.py","gate_replay.py",
                           "paired.py","binary_gate.py","test_mixed_actions.py","MIXED_ACTIONS.md"]))
    pairs=[];facts={}
    for c in (8,16):
        for gate in ("orig","small"):
            start,end=("b6_p_bin",f"r14_r{c}_ofs") if gate=="orig" else (f"r14_r{c}_ssf",f"r14_r{c}_sss")
            l,h=[f"r21_r{c}_{gate}_{k}" for k in ("l","h")]
            assert l in ma.ARMS and h in ma.ARMS
            facts[f"actions_{gate}_{c}"]=[start,l,h,end]
            for new in (l,h,end):
                pairs.extend((new,b) for b in (start,"b6_p_bin",P,M))
            pairs.extend([(l,h),(end,l),(end,h)])
    paired("S21",["R01",*ma.PARENTS,"G21"],d,pairs,facts)
    impact("S21",risk=True)


if __name__=="__main__":
    build()

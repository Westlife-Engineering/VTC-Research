"""R30 declarations only. Run this script after the decision record is in place."""
import layer_drop as ld
from designs import AP, FULL, M, P, paired, write
from stage_b01 import impact


DECISION = "records/R30.md"
CODE = ["layer_drop.py","stage_layer_drop.py","test_layer_drop.py","test_joint_diagnostics.py","LAYER_DROP.md",
        "gate_replay.py","binary_gate.py","binary_inputs.py","switches.py","paired.py",
        "simple_gate.py","support_pairs.py","reference_gate.py","map_store.py",
        "match_gate.py","joint_diagnostics.py","low_action.py","dual_memory.py","two_cuts.py"]
ANCHORS = (P,M,"ag","A192","uniform",FULL,AP)
SOURCES = ["R01","G02","G06","G15","G17","G18","G30"]


def design():
    pairs, facts = [], {}
    for drop in ld.KEEP:
        pk, nm, pj, nj = [ld.arm(drop,*key) for key in ld.MOTHERS]
        facts[drop+"_mean_action"] = [pk,nm,pj,nj]
        pairs.extend([(nm,pk),(nj,pj),(pj,pk),(nj,nm)])
        for mode,high in ld.MOTHERS:
            child = ld.arm(drop,mode,high)
            pairs.extend((child,base) for base in ANCHORS)
            if drop == "all":
                continue
            mother = ld.MOTHERS[mode,high]
            ancestor = "r_"+drop
            pairs.extend([(child,mother),(child,ancestor)])
            facts[f"{drop}_{mode}_{high}_vs_p61"] = [P,ancestor,mother,child]
            if drop == "no16":
                pairs.extend((child,ld.arm(other,mode,high)) for other in ("no24","no8"))
        if drop != "all":
            pairs.append(("r_"+drop,P))
    return pairs, facts


def build():
    write("G30",dict(name="G30",kind="replay",program="layer_drop.py",decision=DECISION,
                     samples=["support","A","calibration"],arms=ld.ARMS,parents=ld.PARENTS,
                     pred=ld.PRED,outputs=ld.OUTPUTS,code=CODE,reserve_bytes=1_500_000_000))
    pairs,facts = design()
    paired("S30",SOURCES,DECISION,pairs,facts,amount=2_500_000_000)
    impact("S30",risk=True)


if __name__ == "__main__":
    build()

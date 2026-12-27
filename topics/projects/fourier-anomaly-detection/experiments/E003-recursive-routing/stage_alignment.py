"""G78. Aligned risk versus within-image displacement, using logged LF/UB trajectories."""
from designs import write,paired,P,M
from stage_b01 import impact,LF,UB
import alignment_gate as ag


def main():
    cfg=ag.config()
    write("G78",cfg)
    by={tuple(x):k for k,x in ag.SPECS.items()}
    assert len(by)==8 and len(set(by.values()))==8
    pairs=[(a,b) for a in ag.ARMS for b in ("r64_all_ub","b6_p_bin","e17_p_no_mean",LF,UB,P,M,"ag","A192")]
    facts={}
    for r in ("cheap","upper","single","pair"):
        pairs.append((by["late",r],by["split",r]))
        if r=="pair":continue
        for g in ("late","split"):
            pairs.append((by[g,"pair"],by[g,r]))
        facts["late_pair_vs_"+r]=[by["split",r],by["late",r],by["split","pair"],by["late","pair"]]
    paired("S78",["R01","G06","G17","G64","G78"],cfg["decision"],pairs,facts,amount=3_000_000_000)
    impact("S78",risk=True)


if __name__=="__main__":main()

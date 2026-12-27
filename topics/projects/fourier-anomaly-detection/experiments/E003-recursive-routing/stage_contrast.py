"""Matched position tests, conditional on a common no-mean gate."""
from designs import paired,write,P,M
import position_contrast as q
from stage_b01 import impact


def design():
    pairs=[]
    facts={}
    for a,(mode,h) in q.SPECS.items():
        pairs.extend((a,b) for b in (q.MOTHERS[h],P,M,"ag","A192","b6_p_bin"))
        if mode=="aligned":
            pairs.extend((a,f"r37_{other}_{h}") for other in q.MODES if other!=mode)
        if mode=="global":
            pairs.append((a,f"r37_raw_{h}"))
        if h=="ub":
            pairs.append((a,q.WITNESSES["p"]))
        if h=="j":
            pairs.append((a,f"r37_{mode}_ub"))
    for mode in q.MODES:
        facts["replace_"+mode]=[q.MOTHERS["ub"],f"r37_{mode}_ub",q.MOTHERS["j"],f"r37_{mode}_j"]
    for mode in q.MODES[1:]:
        facts["location_vs_"+mode]=[f"r37_{m}_{a}" for a in ("ub","j") for m in (mode,"aligned")]
    return pairs,facts


def main():
    doc="records/R37.md"
    write("G37",dict(name="G37",kind="replay",program="position_contrast.py",decision=doc,
          samples=q.SAMPLES,arms=q.ARMS,parents=q.PARENTS,pred=q.PRED,outputs=q.OUTPUTS,
          code=q.CODE+["stage_contrast.py"],reserve_bytes=1_300_000_000))
    paired("S37",["R01","G06","G10","G17","G18","G37"],doc,*design(),amount=2_300_000_000)
    impact("S37",risk=True)


if __name__=="__main__":main()

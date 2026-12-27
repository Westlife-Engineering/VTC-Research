"""Four phase-specific contrasts plus within-draw average contrasts. No seed selection."""
from designs import paired,write,P,M
from stage_b01 import impact
import phase_split as split

DOC="records/R51.md"
ANCHORS=["b6_p_bin",P,M,"ag","A192","r22_typical_pkb","r22_whole_pkb"]


def main():
    cfg=split.config()
    cfg["code"]=list(dict.fromkeys([*cfg["code"],"stage_phase_split.py","donor_match.py","tables.py"]))
    write("G51",cfg)
    pairs=[*split.PAIRS,*[(arm,ref) for arm in split.ARMS for ref in ANCHORS]]
    pairs.extend([(split.C[0],"r45_first8"),(split.D[0],"r45_first8")])
    pred=["R01","G06","G22","G45","G51"]
    paired("S51",pred,DOC,pairs,amount=2500000000)
    impact("S51",risk=True)
    write("D51p",dict(name="D51p",kind="analysis",program="phase_inference.py",
          samples=["A","calibration"],parents=["S51",*pred],pred=pred,decision=DOC,
          code=["paired.py","tables.py","STATS.md","test_phase_inference.py","stage_phase_split.py"],
          outputs=["summary.json","delta.csv","by_product.csv","by_phase.csv"],reserve_bytes=100000000))


if __name__=="__main__":main()

"""R82. Coordinate and update controls with an independent A192 witness."""
from configure import setup,indexed
from designs import paired,P,M
from stage_b01 import impact
from grid_predict import ARMS,ALL

DOC="records/R82.md"
CODE=["stage_grid_predict.py","grid_predict_verify.py","test_grid_predict.py","GRID_PREDICT.md","arm_checks.py",
      "study.py","online_equivalence.py","paired.py","reuse.py","partial_hold.py","test_partial_hold.py"]


def main():
    for name,prior,part in (("R82s",None,"smoke"),("R82v","R82s","regression"),("R82","R82v",None)):
        opt={} if part else indexed()
        assets=["logs/tie-grid-02.log"]
        if not part:assets.append(opt["reuse_index"]["path"])
        setup(name,["R01","R19"]+([prior] if prior else []),ALL if part else ARMS,
              decision=DOC,round_id="R82",samples=[part] if part else None,extension="grid_predict",
              extra=CODE,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500_000_000 if part else 3_000_000_000,check_arms=True,repeat_parent=prior,**opt)
    g,b,gf,bf,l,x=ARMS
    pairs=[(u,a) for u in ARMS for a in ("j12_joint","ag","A192",P,M,"b6_p_bin","r60_uen","c18_p_j")]
    pairs.extend([(g,b),(gf,bf),(g,gf),(b,bf),(g,l),(gf,l),(b,l),(g,x),(x,b),(x,l)])
    paired("S82",["R01","G06","R12","R19","G60","R82"],DOC,pairs,
           {"spatial_update":[bf,gf,b,g]},amount=3_000_000_000)
    impact("S82",risk=True)


if __name__=="__main__":main()

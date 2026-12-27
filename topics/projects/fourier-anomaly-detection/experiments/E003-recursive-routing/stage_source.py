"""R76. Test selected-source distance offsets against same-amount and frozen controls."""
from control import E,R,sha
from configure import setup,indexed
from designs import paired,P,M
from stage_b01 import impact
from source_router import ARMS,ALL

DOC="records/R76.md"
CODE=["stage_source.py","source_penalty.py","source_penalty.cpp","test_source_penalty.py","SOURCE_PENALTY.md",
      "source_verify.py","test_source_router.py","SOURCE_ROUTER.md","joint.py","joint.cpp",
      "online_equivalence.py","arm_checks.py","study.py","paired.py","reuse.py","partial_hold.py","test_partial_hold.py"]


def main():
    assert sha(R/"build/source_penalty_v1.so")=="6a3a0f52695409140d6e1a9241fc680d8cd59871966fc44f1e0ddadcf86044e9"
    assert sha(E/"source_penalty.cpp")=="8203eeec7267e9bd59307f8b6e9a5735bb6c96c64e003c0568856173f91c5c0f"
    assert all((E/f).is_file() for f in CODE)
    for name,prior,part in (("R76s",None,"smoke"),("R76v","R76s","regression"),("R76","R76v",None)):
        opt={} if part else indexed()
        assets=["build/source_penalty_v1.so","build/joint_v1.so","logs/source-build-01.log","logs/source-both-01.log"]
        if not part:assets.append(opt["reuse_index"]["path"])
        setup(name,["R01","R12","R19"]+([prior] if prior else []),ALL if part else ARMS,
              decision=DOC,round_id="R76",samples=[part] if part else None,extension="source_router",
              extra=CODE,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500_000_000 if part else 3_000_000_000,check_arms=True,repeat_parent=prior,**opt)
    s,p,t,f,r=ARMS
    pairs=[(a,b) for a in ARMS for b in ("j12_joint","j12_frozen","j12_diverse","ag","A192",P,M,
                                          "b6_p_bin","r60_uen","c18_p_j")]
    pairs.extend([(s,p),(s,t),(s,f),(s,r),(p,r),(p,t),(p,f),(r,f),(r,t),(t,f)])
    paired("S76",["R01","G06","R12","R19","G60","R76"],DOC,pairs,
           {"source_update":["j12_frozen",f,"j12_joint",s]},amount=3_000_000_000)
    impact("S76",risk=True)


if __name__=="__main__":main()

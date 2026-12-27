"""R73. Weighted orthogonal remainder vs strongest line or first line."""
from control import E,R,sha
from configure import setup,indexed
from designs import paired,P,M
from stage_b01 import impact
from stage_prototype import CODE as PREREQUISITES
from pivot_router import ARMS,ALL

DOC="records/R73.md"
CODE=[*PREREQUISITES,"stage_pivot.py","pivot_core.py","pivot_core.cpp","test_pivot_core.py",
      "pivot_verify.py","test_pivot_router.py","PIVOT_ROUTER.md","direction_router.py",
      "online_equivalence.py","partial_hold.py","test_partial_hold.py","PIVOT_CORE.md"]


def main():
    assert sha(R/"build/pivot_core_v1.so")=="379910f15b0d1cd916e2054f939a1c534bfedb94561f869b66dbb7a3b1f7e8a9"
    assert sha(E/"pivot_core.cpp")=="fcf9c7083eba89f7e306e74cceb92440efd52007c84138e8d14cbbfa3db14f2f"
    assert all((E/f).is_file() for f in CODE)
    for name,prior,part in (("R73s",None,"smoke"),("R73v","R73s","regression"),("R73","R73v",None)):
        opt={} if part else indexed()
        assets=["build/pivot_core_v1.so","logs/pivot-build-01.log","logs/pivot-both-01.log"]
        if not part:assets.append(opt["reuse_index"]["path"])
        setup(name,["R01","R12","R19"]+([prior] if prior else []),ALL if part else ARMS,
              decision=DOC,round_id="R73",samples=[part] if part else None,extension="pivot_router",
              extra=CODE,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500_000_000 if part else 5_000_000_000,check_arms=True,repeat_parent=prior,**opt)
    s,l,f,x,y,u,t=ARMS
    pairs=[(a,b) for a in ARMS for b in ("j12_joint","j12_diverse","ag","A192",P,M,"b6_p_bin","r60_uen","c18_p_j")]
    pairs.extend([(s,l),(s,f),(l,f),(s,x),(l,y),(x,y),(s,u),(s,t),(t,x),(l,u)])
    paired("S73",["R01","G06","R12","R19","G60","R73"],DOC,pairs,
           {"residual_span":[y,l,x,s]},amount=3_000_000_000)
    impact("S73",risk=True)


if __name__=="__main__":main()

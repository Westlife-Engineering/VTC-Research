"""R57. A complete cube with conditional changes at both values of each third factor."""
from configure import setup,indexed
from control import R,E,sha
from designs import paired,write,P,M
from stage_b01 import impact
from verify_run import state_for
from frozen_route import ALL,ARMS,PARENT,OFF
from frozen_verify import LABELS
import one_side

DOC="records/R57.md"
CODE=["frozen_lf.py","frozen_lf.cpp","FROZEN_LF.md","test_frozen_lf.py","stage_frozen_lf.py",
      "frozen_verify.py","test_frozen_route.py","residual_track.py","online_equivalence.py",
      "tracks.py","TRACKS.md","study.py","joint.py","joint.cpp","live_cuts.py","binary_gate.py",
      "gate_replay.py","paired.py","arm_checks.py","reuse.py","one_side.py","impact.py","tables.py"]


def design():
    local=[(LABELS[j],LABELS[i]) for i in range(8) for j in range(i+1,8) if i//2==j//2 or i%2==j%2]
    local.extend((a,PARENT) for a in ARMS[1::2])
    factors={}
    # Bits 1,2,4 mean no ordinary coverage, frozen residual order, frozen ordinary values.
    for first,second,last,pair,held in [(2,4,1,"rank_values","penalty_off"),
                                      (2,1,4,"rank_no_penalty","freeze_values"),
                                      (4,1,2,"values_no_penalty","freeze_rank")]:
        for v in [0,1]:
            factors[pair+"_given_"+held+str(v)]=[LABELS[last*v+bit] for bit in [0,first,second,first+second]]
    pairs=local+[(a,b) for a in ARMS for b in (P,M,"ag","A192","uniform","b6_p_bin","r27_zero")]
    return pairs,local,factors


def main():
    assert sha(R/"build/joint_v1.so")==state_for("R19")[1]["assets"][str(R/"build/joint_v1.so")]
    assert sha(R/"build/frozen_lf_v1.so")=="899c8d9c5d850a2bfa51aa7d0abcb1bcee8b93571e966e0b4e40f0afae45bba6"
    log=R/"logs/frozen-lf-build-01.log"
    import os
    from pathlib import Path
    for p in [Path(os.environ["E1"])/"bank/trajectory.cpp",Path(os.environ["E6"])/"extension/cross_routes.cpp",
              E/"frozen_lf.cpp",E/"frozen_lf.py"]:
        assert str(p)+" "+sha(p) in log.read_text().splitlines()
    for name,prior,part in (("R57s",None,"smoke"),("R57v","R57s","regression"),("R57","R57v",None)):
        ext={} if part else indexed()
        assets=["build/joint_v1.so","build/frozen_lf_v1.so","logs/frozen-lf-build-01.log",
                "logs/frozen-lf-core-01.log","logs/frozen-route-02.log"]+([] if part else [ext["reuse_index"]["path"]])
        setup(name,["R01","R19","R46"]+([prior] if prior else []),ALL if part else ARMS,
              decision=DOC,round_id="R57",samples=[part] if part else None,extension="frozen_route",
              extra=CODE,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500000000 if part else 2000000000,check_arms=True,repeat_parent=prior,**ext)
    pairs,local,facts=design()
    paired("S57",["R01","G06","R19","R27","R46","R57"],DOC,pairs,facts,amount=2700000000)
    impact("S57",risk=True)
    write("D57h",one_side.config("S57","D57h",local,"L"))


if __name__=="__main__":main()

"""R55. Compare fixed-neighbor counts, sources and assignment at the matched c18 gate."""
from configure import setup,indexed
from control import R,sha
from designs import paired,write,P,M
from stage_b01 import impact
from verify_run import state_for
from within_residual import ALL,ARMS,PARENT
from within_verify import ONE
import one_side

DOC="records/R55.md"
CODE=["within_verify.py","test_within_residual.py","test_within_verify.py","stage_within.py",
      "centered_router.py","online_equivalence.py","study.py","joint.py","joint.cpp",
      "live_cuts.py","binary_gate.py","gate_replay.py","paired.py","arm_checks.py","reuse.py",
      "one_side.py","impact.py","tables.py"]


def design():
    q,s,g,qs,ns=ARMS
    local=[(a,b) for a in ARMS for b in (PARENT,"r27_zero",ONE,"r36_image")]
    local.extend([(q,s),(q,g),(q,qs),(qs,ns),(q,ns),(g,qs),(ns,"r27_shift"),(PARENT,ONE)])
    facts=dict(reference_by_count=[PARENT,ONE,q,s],reference_by_permutation=[PARENT,ns,q,qs])
    pairs=local+[(a,b) for a in ARMS for b in (P,M,"b6_p_bin","ag","A192","uniform")]
    return pairs,local,facts


def main():
    assert sha(R/"build/joint_v1.so")==state_for("R19")[1]["assets"][str(R/"build/joint_v1.so")]
    for name,prior,part in (("R55s",None,"smoke"),("R55v","R55s","regression"),("R55","R55v",None)):
        ext={} if part else indexed()
        assets=["build/joint_v1.so","logs/within-check-01.log"]+([] if part else [ext["reuse_index"]["path"]])
        setup(name,["R01","R19","R27"]+([prior] if prior else []),ALL if part else ARMS,
              decision=DOC,round_id="R55",samples=[part] if part else None,extension="within_residual",
              extra=CODE,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500000000 if part else 2000000000,check_arms=True,repeat_parent=prior,**ext)
    pairs,local,facts=design()
    paired("S55",["R01","G06","R19","R27","R36","R55"],DOC,pairs,facts,amount=2500000000)
    impact("S55",risk=True)
    write("D55h",one_side.config("S55","D55h",local,"L"))


if __name__=="__main__":main()

"""R36. Same query and gate, a single center instead of a nearest-neighbor residual."""
from centered_router import ARMS,CHECK,PARENT
from configure import setup,indexed
from control import R,sha
from designs import paired,write,P,M
from stage_b01 import impact
from verify_run import state_for
import one_side


DOC="records/R36.md"
CODE=["stage_centered.py","centered_router.py","centered_verify.py","test_centered_router.py",
      "test_centered_verify.py","CENTERED.md","study.py","joint.py","joint.cpp","test_joint.py","live_cuts.py",
      "binary_gate.py","gate_replay.py","paired.py","arm_checks.py","reuse.py","one_side.py","impact.py","tables.py"]


def design():
    image,product,offset=ARMS
    same=[(a,b) for a in ARMS for b in (PARENT,"r27_zero","r27_full1","r27_mean")]
    same.extend([(image,product),(product,offset),(image,offset)])
    pairs=same+[(a,b) for a in ARMS for b in (P,M,"b6_p_bin","ag","A192","uniform")]
    return pairs,same


def main():
    assert sha(R/"build/joint_v1.so")==state_for("R12")[1]["assets"][str(R/"build/joint_v1.so")]
    base=["build/joint_v1.so","logs/centered-check-01.log"]
    for name,prior,part in (("R36s",None,"smoke"),("R36v","R36s","regression"),("R36","R36v",None)):
        ext={} if part else indexed()
        assets=base+([] if part else [ext["reuse_index"]["path"]])
        setup(name,["R01","R19"]+([prior] if prior else []),[CHECK,*ARMS] if part else ARMS,
              decision=DOC,round_id="R36",samples=[part] if part else None,extension="centered_router",
              extra=CODE,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500000000 if part else 1400000000,check_arms=True,repeat_parent=prior,**ext)
    pairs,same=design()
    paired("S36",["R01","G06","R19","R27","R36"],DOC,pairs)
    impact("S36",risk=True)
    write("D36h",one_side.config("S36","D36h",same,"L"))


if __name__=="__main__":main()

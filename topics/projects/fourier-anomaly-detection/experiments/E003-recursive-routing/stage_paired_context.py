"""R59. Confirm 96 J anchors plus one comparison per anchor."""
from paired_context import PARENT,ALL,ARMS,SIM,BLIND,FAR,NEAR,FREE
from control import R,sha
from configure import setup,indexed
from designs import paired,write,P,M
from stage_b01 import impact
from verify_run import state_for
import one_side

DOC="records/R59.md"
CODE=["paired_context_verify.py","stage_paired_context.py","test_paired_context.py",
      "PAIRED_CONTEXT.md","study.py","joint.py","joint.cpp","test_joint.py","live_cuts.py",
      "binary_gate.py","gate_replay.py","paired.py","arm_checks.py","online_equivalence.py",
      "reuse.py","one_side.py","impact.py","tables.py"]


def main():
    assert sha(R/"build/joint_v1.so")==state_for("R19")[1]["assets"][str(R/"build/joint_v1.so")]
    for name,prior,part in (("R59s",None,"smoke"),("R59v","R59s","regression"),("R59","R59v",None)):
        ext={} if part else indexed()
        assets=["build/joint_v1.so","logs/paired-context-01.log"]+([] if part else [ext["reuse_index"]["path"]])
        setup(name,["R01","R19"]+([prior] if prior else []),ALL if part else ARMS,
              decision=DOC,round_id="R59",samples=[part] if part else None,extension="paired_context",
              extra=CODE,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500000000 if part else 1600000000,check_arms=True,repeat_parent=prior,**ext)
    common=[(a,PARENT) for a in ARMS]+[(SIM,b) for b in (BLIND,FAR,NEAR,FREE)]
    common+=[(a,BLIND) for a in (FAR,NEAR)]
    pairs=common+[(a,b) for a in ARMS for b in (P,M,"ag","A192","uniform","b6_p_bin")]
    paired("S59",["R01","G06","R19","R59"],DOC,pairs)
    impact("S59",risk=True)
    write("D59h",one_side.config("S59","D59h",common,"H"))


if __name__=="__main__":main()

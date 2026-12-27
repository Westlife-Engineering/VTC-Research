"""R43. Equal-dose, within-band substitutions in low-gate queries."""
from band_dose import PARENT,ALL,ARMS
from control import R,sha
from configure import setup,indexed
from designs import paired,write,P,M
from stage_b01 import impact
from verify_run import state_for
import one_side

DOC="records/R43.md"
CODE=["band_dose_verify.py","stage_band_dose.py","test_band_dose.py","test_band_dose_verify.py",
      "BAND_DOSE.md","study.py","joint.py","joint.cpp","test_joint.py","live_cuts.py",
      "binary_gate.py","gate_replay.py","paired.py","arm_checks.py","reuse.py","one_side.py","impact.py","tables.py"]


def main():
    assert sha(R/"build/joint_v1.so")==state_for("R19")[1]["assets"][str(R/"build/joint_v1.so")]
    for name,prior,part in (("R43s",None,"smoke"),("R43v","R43s","regression"),("R43","R43v",None)):
        ext={} if part else indexed()
        assets=["build/joint_v1.so","logs/band-dose-02.log"]+([] if part else [ext["reuse_index"]["path"]])
        setup(name,["R01","R19"]+([prior] if prior else []),ALL if part else ARMS,
              decision=DOC,round_id="R43",samples=[part] if part else None,extension="band_dose",
              extra=CODE,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500000000 if part else 1600000000,check_arms=True,repeat_parent=prior,**ext)
    lo,hi,both=ARMS
    common=[(a,b) for a in ARMS for b in (PARENT,"r41_bin_l")]+[(both,lo),(both,hi),(hi,lo)]
    pairs=common+[(a,b) for a in ARMS for b in (P,M,"ag","A192","uniform","b6_p_bin")]
    paired("S43",["R01","G06","R19","G41","R43"],DOC,pairs,{"replace_half":[PARENT,lo,hi,both]})
    impact("S43",risk=True)
    write("D43h",one_side.config("S43","D43h",common,"L"))


if __name__=="__main__":main()

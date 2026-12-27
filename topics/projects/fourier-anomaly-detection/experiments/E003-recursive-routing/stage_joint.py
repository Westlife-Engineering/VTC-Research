"""R12 inference, followed by paired tests and branch diagnostics."""
from configure import extension_series
from designs import P,M,FULL,paired
from stage_b01 import impact
from joint_router import MODES,CHECK


def stage():
    d="records/R12.md"
    names=list(MODES)
    extension_series("R12","joint_router",d,["ag",CHECK],names,names,
                     ["joint.py","joint.cpp","JOINT.md","test_joint.py","test_joint_router.py","stage_joint.py"],
                     ["build/joint_v1.so","logs/joint-check-01.log"],True,600_000_000)
    pairs=[(a,b) for a in names for b in ["ag","fg","A192","uniform",M,P,FULL]]
    pairs.extend([(names[0],names[1]),(names[0],names[2]),(names[1],"ff")])
    paired("S12",["R01","R12"],d,pairs)
    impact("S12",risk=True)


if __name__=="__main__":
    stage()

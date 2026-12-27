"""GPU waves to independently confirm previously frozen G17, G15 and G18 choices."""
import live_cuts as live
from configure import setup


def build():
    code = ["live_verify.py","stage_live.py","study.py","arm_checks.py","LIVE_CUTS.md",
            "test_live_cuts.py","binary_gate.py","gate_replay.py","paired.py",
            "joint.py","joint.cpp","test_joint.py","test_binary_gate.py"]
    for tag,earlier,group in (("R19s",None,"smoke"),("R19v","R19s","regression"),("R19","R19v",None)):
        parents=["R01","R00a1","R12"]+([earlier] if earlier else [])
        setup(tag,parents,live.ARMS,extension="live_cuts",decision="records/R19.md",round_id="R19",
              check_arms=True,audit=group is not None,samples=[group] if group else None,
              cpu_parents=["G06","G15","G17","G18"],assets=["logs/R19-synth-01.log","build/joint_v1.so"],
              extra=code,amount=500000000 if group else 1000000000,workers=6 if group=="smoke" else 8)


if __name__=="__main__":
    build()

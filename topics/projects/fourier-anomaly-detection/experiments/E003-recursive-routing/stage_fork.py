"""R40. Live one-trajectory confirmation for G34 and G35."""
from control import E,R,get,sha
from configure import setup
from fork_router import ARMS
from fork_verify import metadata
from verify_run import state_for


def main():
    assert sha(R/"build/joint_v1.so")==state_for("R19")[1]["assets"][str(R/"build/joint_v1.so")]
    d=metadata(get(R/"bank/certified.json")["products"])
    assert len(d)==27 and sum(r["n"] for r in d.values())==844
    assets=["build/joint_v1.so","logs/r40-fork-02.log"]
    code=[*get(E/"configs/G35.json")["code"],"joint.py","joint.cpp","test_joint.py","binary_gate.py",
          "online_equivalence.py","fork_verify.py","stage_fork.py","arm_checks.py","study.py","tracks.py",
          "FORK_ROUTER.md","test_fork_router.py","test_fork_verify.py"]
    for name,prior,part in (("R40s",None,"smoke"),("R40v","R40s","regression"),("R40","R40v",None)):
        setup(name,["R01","R00a1","R19"]+([prior] if prior else []),ARMS,
              decision="records/R40.md",round_id="R40",samples=[part] if part else None,extension="fork_router",
              extra=code,assets=assets,cache=False,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500000000 if part else 1600000000,check_arms=True,repeat_parent=prior,
              cpu_parents=["G34","G35"])


if __name__=="__main__":main()

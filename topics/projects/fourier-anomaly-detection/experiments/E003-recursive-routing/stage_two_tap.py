"""R52. Freeze both existing three-action and two-action no16 decisions."""
from configure import setup
from control import R,E,get,sha
from verify_run import state_for
from two_tap_router import ARMS
from two_tap_verify import metadata

def main(log):
    assert sha(R/"build/joint_v1.so")==state_for("R19")[1]["assets"][str(R/"build/joint_v1.so")]
    d=metadata(get(R/"bank/certified.json")["products"])
    assert len(d)==27 and sum(r["n"] for r in d.values())==844
    assets=["build/joint_v1.so","logs/"+log+".log"]
    code=[*get(E/"configs/G50.json")["code"],"keep_diffuse.py","joint.py","joint.cpp",
          "online_equivalence.py","two_tap_verify.py","stage_two_tap.py","arm_checks.py","study.py",
          "test_two_tap.py","test_joint.py","map_store.py","gate_replay.py"]
    for name,prior,part in (("R52s",None,"smoke"),("R52v","R52s","regression"),("R52","R52v",None)):
        setup(name,["R01","R00a1","Q09","R19"]+([prior] if prior else []),ARMS,
              decision="records/R52.md",round_id="R52",samples=[part] if part else None,extension="two_tap_router",
              extra=code,assets=assets,cache=False,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500000000 if part else 2000000000,check_arms=True,repeat_parent=prior,
              cpu_parents=["G30","G50"])


if __name__=="__main__":
    import sys
    main(sys.argv[1])

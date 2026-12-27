"""R39. Physical confirmation, including file, fit, gate and selection signatures."""
from control import E,R,get,sha
from configure import setup
from medoid_router import ARMS
from medoid_verify import metadata
from study import path_for
from verify_run import state_for


def main():
    assert sha(R/"build/joint_v1.so")==state_for("R19")[1]["assets"][str(R/"build/joint_v1.so")]
    book=path_for("D22","out/summary.json")
    products=get(book)["products"]
    assert len(products)==27 and sum(x["n"] for x in products.values())==844
    expected=metadata(products)
    assert len(expected)==27
    paths=[book,path_for("G22","out/fits.json"),*(path_for("D22",f"out/{k}.npy") for k in sorted(products))]
    assets=["build/joint_v1.so","logs/r39-compact-02.log",*[str(p.relative_to(R)) for p in paths]]
    code=[*get(E/"configs/G22.json")["code"],"joint.py","joint.cpp","test_joint.py","live_cuts.py",
          "online_equivalence.py","medoid_verify.py","stage_medoid.py","arm_checks.py",
          "MEDOID_ROUTER.md","test_medoid_router.py","test_medoid_verify.py"]
    for name,prior,part in (("R39s",None,"smoke"),("R39v","R39s","regression"),("R39","R39v",None)):
        setup(name,["R01","R00a1","R19"]+([prior] if prior else []),ARMS,
              decision="records/R39.md",round_id="R39",samples=[part] if part else None,extension="medoid_router",
              extra=code,assets=assets,cache=False,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500000000 if part else 1600000000,check_arms=True,repeat_parent=prior,
              cpu_parents=["D22","G22","G38"])


if __name__=="__main__":main()

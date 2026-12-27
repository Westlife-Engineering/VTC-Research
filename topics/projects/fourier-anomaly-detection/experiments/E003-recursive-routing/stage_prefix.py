"""Direct physical U09 prefill equivalence and early exit."""
import prefix_router as pr
from configure import setup
from study import path_for,R


def build():
    support=pr.config()
    assets=support["assets"]+["logs/U09-synth-01.log",str(path_for("G09","out/analysis.csv").relative_to(R))]
    code=["prefix_verify.py","stage_prefix.py","study.py","arm_checks.py","reduced.py","refs.py","map_store.py",
          "binary_gate.py","gate_replay.py","paired.py","PREFIX_ROUTER.md","test_prefix_router.py",
          "records/U09.md"]
    for tag,earlier,group in (("U09s",None,"smoke"),("U09v","U09s","regression"),("U09","U09v",None)):
        parents=["R01","R00a1","Q09"]+([earlier] if earlier else [])
        setup(tag,parents,pr.ARMS,extension="prefix_router",decision="records/U09-gpu.md",round_id="U09",
              check_arms=True,audit=group is not None,samples=[group] if group else None,
              cpu_parents=["D01","G06","G09"],assets=assets,extra=code,
              amount=500000000 if group else 1000000000,workers=6 if group=="smoke" else 8,
              support_plan=support)


if __name__=="__main__":
    build()

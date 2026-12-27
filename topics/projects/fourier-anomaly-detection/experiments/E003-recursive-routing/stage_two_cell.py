"""Physical U20 gates. Preload only reference data and registered implementations."""
from configure import setup
import two_cell_router as u
from control import R, sha


def build():
    refs=u.pr.config()
    assert sha(R/"build/two_cell_host_v1.so")=="604182ea5258d814b515f1a8b0b9d7617602282466b13620d4eb61874d9a4cde"
    assets=refs["assets"]+["logs/U20-synth-01.log","logs/U20-check-01.log","build/two_cell_host_v1.so"]
    code=["two_cell_host.py","two_cell_host.cpp","live_cuts.py","prefix_router.py","prefix_verify.py",
          "two_cell_verify.py","two_cell.py","simple_gate.py","reference_gate.py","joint.py","arm_checks.py",
          "binary_inputs.py","binary_gate.py","gate_replay.py","switches.py","paired.py","tables.py",
          "study.py","stage_two_cell.py","map_store.py","reduced.py","refs.py","support_pairs.py",
          "test_two_cell_router.py","test_two_cell_host.py","test_two_cell.py","test_two_cell_verify.py",
          "test_prefix_router.py","TWO_CELL_HOST.md","records/D20.md"]
    for tag,earlier,group in (("U20s",None,"smoke"),("U20v","U20s","regression"),("U20","U20v",None)):
        parents=["R01","R00a1","Q09"]+([earlier] if earlier else [])
        setup(tag,parents,u.ARMS,extension="two_cell_router",decision="records/U20.md",round_id="U20",
              check_arms=True,audit=group is not None,samples=[group] if group else None,
              cpu_parents=["D01","D09","G17","D20"],assets=assets,extra=code,
              amount=500000000 if group else 1500000000,workers=6 if group=="smoke" else 8,
              support_plan=refs)


if __name__=="__main__":
    build()

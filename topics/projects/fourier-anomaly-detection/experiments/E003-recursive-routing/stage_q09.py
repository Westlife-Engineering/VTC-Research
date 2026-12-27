"""Prepare physical replay checks before the separate data collection pass."""
from configure import setup
from study import path_for, state_for, R
from map_store import FEATURES,STAGES
import sys

STEPS=("Q09s1","Q09v","Q09")


def build(name):
    i=STEPS.index(name)
    pool=list(STAGES)[i]
    prior=["R00a1","R01"]+([STEPS[i-1]] if i else [])
    earlier=prior[-1] if i else None
    witness=["R03s","R03v",None][i]
    if witness:prior.append(witness)
    orderfile=str(path_for("D01","out/orders.json").relative_to(R))
    extra=["map_store.py","patch_minima.py","patch_shortlist.py","patch_signals.py","study.py",
           "worker.py","stage_q09.py","test_maps.py","test_patch_minima.py","test_patch_shortlist.py",
           "PATCH_MINIMA.md","PATCH_SHORTLIST.md","records/R10.md","records/Q09.md","configure.py","records/Q09s1.md"]
    setup(name,prior,["reference_maxima","local_probes"],decision="records/R09.md",round_id="R09",
          samples=["support",*STAGES[pool]],extra=extra,assets=[orderfile,"logs/Q09-cpu-01.log","logs/Q09-cpu-02.log","logs/Q09-merger-check-03.log"],
          stage="audit",audit=i<2,amount=18_000_000_000 if i==2 else 500_000_000,
          workers=8,focus="references",map_pool=pool,auxiliary=list(FEATURES),
          prompt_source=state_for("R01")[0].name,orders=orderfile,repeat_parent=earlier,
          merger_witness=witness,retry_parent=None if i else "Q09s",
          cpu_parents=["D01","D09"])


if __name__=="__main__":
    build(sys.argv[1])

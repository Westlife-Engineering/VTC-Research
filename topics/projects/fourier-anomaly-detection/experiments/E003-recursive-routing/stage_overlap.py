"""R94. Freeze the scheduling intervention independently of the accepted serial algorithm."""
from __future__ import annotations

import argparse

from configure import setup
from control import E, R, sha
from mosaic_verify import LEVELS
from overlap_verify import ARMS, PARENT
from verify_run import state_for

DECISION = "records/R94.md"
SUITE = ["overlap_check.py","overlap_verify.py","overlap_worker.py","stage_overlap.py",
         "test_overlap_path.py","test_overlap_verify.py","test_stage_overlap.py",
         "OVERLAP_PATH.md","OVERLAP_CHECK.md","online.py","timing_schedule.py",
         "mosaic_worker.py","mosaic_verify.py","mosaic_tower.py","mosaic_cues.py",
         "configure.py","designs.py"]
INHERIT = ("frontend.py","joint.cpp","joint.py","minimal.cpp","minimal.py","live_cuts.py",
           "binary_gate.py","simple_medoid.py","route_arms.py","medoid_router.py","row_memory.py")


def locked():
    _,parent,state = state_for("R69")
    assert state["status"]=="verified"
    cfg = parent["config"]
    assert cfg["arms"][0]==PARENT and cfg["extension"]=="simple_medoid"
    assert cfg["k"]==192 and cfg["size"]==672 and cfg["samples"]==LEVELS["complete"]
    assert cfg["cpu_parents"]==["D22","G66"] and not cfg.get("cache_run")
    for k in INHERIT:
        assert sha(E/k)==parent["code"][k],k
    for a in cfg["assets"]:
        assert sha(R/a)==parent["assets"][str(R/a)],a
    return cfg


def stage(name,level,prev=None,retry=None):
    assert (level=="smoke")==(prev is None)
    source=locked()
    opts={"retry_parent":retry} if retry else {}
    setup(name,["R69"]+([prev] if prev else []),ARMS,decision=DECISION,
          round_id="R94",stage="overlap",level=level,workers=6 if level=="smoke" else 8,
          samples=LEVELS[level],extension="overlap_path",extensions=dict.fromkeys(ARMS,"overlap_path"),
          extra=source["code"]+SUITE,assets=source["assets"]+["logs/r94-shared-01.log"],
          audit=level!="complete",k=192,repeat_parent=prev,
          amount=1_200_000_000 if level=="complete" else 100_000_000,
          cpu_parents=source["cpu_parents"],**opts)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("level",choices=list(LEVELS))
    parser.add_argument("--prev")
    parser.add_argument("--retry")
    stage(**vars(parser.parse_args()))

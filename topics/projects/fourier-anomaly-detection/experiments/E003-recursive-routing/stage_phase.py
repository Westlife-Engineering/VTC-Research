"""R140 configurations only. Preserve H1 as the original uniform row in the quality pool."""
import argparse

from configure import setup
from control import get
from designs import write, paired
from launch import FROZEN
import phase_plan as p


CODE=["phase_plan.py","phase_worker.py","phase_verify.py","test_phase_verify.py","stage_phase.py",
      "PHASE_GRID.md","frontend.py","worker.py","route_arms.py","study.py","runio.py","verify_run.py",
      "configure.py","designs.py","paired.py","directed_verify.py"]


def build(name,level,prev=None,retry=None):
    assert (level=="smoke")==(prev is None)
    setup(name,["R01"]+([prev] if prev else []),p.ARMS,stage=p.STAGE,round_id="R140",decision=p.DOC,
          samples=p.LEVELS[level],k=192,level=level,audit=level!="complete",
          cache=level=="complete",reference_run=get(FROZEN/"R01.json")["run_id"],
          workers=6 if level=="smoke" else 8,
          amount=dict(smoke=100_000_000,regression=200_000_000,complete=1_500_000_000)[level],
          repeat_parent=prev,extra=CODE,positions=p.POSITIONS,**({"retry_parent":retry} if retry else {}))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("level",choices=[*p.LEVELS,"score","effects"])
    a.add_argument("--prev")
    a.add_argument("--retry")
    a.add_argument("--score",default="S140")
    opt=a.parse_args()
    if opt.level=="score":
        paired(opt.name,p.PARENTS+[opt.prev or "R140"],p.DOC,p.PAIRS,arms=p.NAMES,amount=3_000_000_000)
    elif opt.level=="effects":
        import phase_effects
        write(opt.name,phase_effects.config(opt.name,opt.prev or "R140",opt.score))
    else:
        build(opt.name,opt.level,opt.prev,opt.retry)

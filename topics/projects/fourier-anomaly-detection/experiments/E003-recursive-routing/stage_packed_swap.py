"""Conditional A-only test of the two numerical pathways in R138."""
import argparse
from configure import setup
from control import get, R
from designs import write
from launch import FROZEN
from study import path_for
import packed_swap as p


CODE=["packed_swap.py","packed_swap_worker.py","packed_swap_verify.py","stage_packed_swap.py",
      "test_packed_swap.py","phase_worker.py","phase_verify.py","phase_plan.py","packed_window.py",
      "mask_reuse.py","packed_drift.py","packed_plan.py","frontend.py","worker.py","runio.py",
      "study.py","verify_run.py","configure.py","designs.py","paired.py","route_arms.py","directed_verify.py"]


def build(name,level,prev=None,retry=None,index="D144i",job="R138"):
    assert (level=="smoke")==(prev is None)
    report=get(path_for(index,"out/summary.json"))
    if not report["trigger"]:
        raise ValueError("No selector merits a crossed intervention")
    inp=str(path_for(index,"out/index.json").relative_to(R))
    setup(name,["R01","R94","R03",job]+([prev] if prev else []),p.ARMS,
          stage=p.STAGE,round_id="R144",decision=p.DOC,level=level,samples=p.LEVELS[level],
          k=192,cache=level=="complete",audit=level!="complete",repeat_parent=prev,
          reference_run=get(FROZEN/"R01.json")["run_id"],packed_job=job,
          cpu_parents=[index],extra=CODE,assets=[inp],assignment=inp,seeds=list(p.SEEDS),
          workers=6 if level=="smoke" else 8,
          amount=dict(smoke=100_000_000,regression=200_000_000,complete=1_000_000_000)[level],
          **({"retry_parent":retry} if retry else {}))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("level",choices=[*p.LEVELS,"index","effects"])
    a.add_argument("--prev")
    a.add_argument("--index",default="D144i")
    a.add_argument("--job",default="R138")
    a.add_argument("--retry")
    x=a.parse_args()
    if x.level=="index":
        write(x.name,p.config(x.name,x.job))
    elif x.level=="effects":
        import packed_swap_effects as stats
        write(x.name,stats.config(x.name,x.prev or "R144",x.index,"S138"))
    else:
        build(x.name,x.level,x.prev,x.retry,x.index,x.job)

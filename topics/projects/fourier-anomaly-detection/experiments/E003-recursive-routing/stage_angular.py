"""Create named R115 stages. All prediction inputs share the original R01 calibration lock."""
from __future__ import annotations
import argparse

from configure import setup
from control import get
from designs import paired, write, FULL, P, M, AP
from launch import FROZEN
from angular_verify import ARMS, MODES, LAYOUTS, LEVELS

DOC="records/R115.md"
CODE=["stage_angular.py","angular_worker.py","angular_verify.py","angular_rows.py","angular_stats.py",
      "swap_effects.py","carrier_verify.py","carrier_worker.py","carrier_source.py","test_angular_verify.py",
      "test_angular_rows.py","ANGULAR_ROWS.md","partition_verify.py","partition_check.py","directed_verify.py",
      "mosaic_verify.py","worker.py","study.py","configure.py","designs.py","budget_source.py",
      "swap_matched.py","paired.py","route_arms.py","angular_effects.py","test_carrier.py",
      "test_angular_stats.py","ANGULAR_STATS.md"]


def stage(name,level,prev=None,retry=None):
    assert (level=="smoke")==(prev is None)
    setup(name,["R01"]+([prev] if prev else []),ARMS,
          decision=DOC,round_id="R115",stage="angular",samples=LEVELS[level],k=192,level=level,
          audit=level!="complete",cache=level=="complete",reference_run=get(FROZEN/"R01.json")["run_id"],
          workers=6 if level=="smoke" else 8,amount=1_500_000_000 if level=="complete" else 100_000_000,
          repeat_parent=prev,extra=CODE,layouts=LAYOUTS,modes=MODES,**({"retry_parent":retry} if retry else {}))


def comparisons():
    import angular_stats as stats
    refs=[P,M,AP,FULL,"ag","r69_mad","A192","uniform"]
    assert set(stats.ARMS)==set(ARMS) and dict(stats.LAYOUTS)==LAYOUTS
    pairs=[tuple(r) for r in stats.PAIRS]
    assert len(set(pairs))==14
    pairs.extend((a,b) for a in ARMS for b in refs)
    pairs.extend(("a115_A_"+k,"a115_U_"+k) for k in MODES)
    factors={mode:["uniform","a115_U_"+mode,"A192","a115_A_"+mode] for mode in MODES}
    return list(dict.fromkeys(pairs)),factors,[*refs,*ARMS]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("level",choices=[*LEVELS,"score","effects"])
    p.add_argument("--prev")
    p.add_argument("--retry")
    p.add_argument("--score",default="S115")
    args=p.parse_args()
    if args.level=="score":
        paired(args.name,["R01","R69",args.prev or "R115"],DOC,*comparisons(),amount=3_000_000_000)
    elif args.level=="effects":
        import angular_effects
        write(args.name,angular_effects.config(args.name,args.score,args.prev or "R115"))
    else:
        stage(args.name,args.level,args.prev,args.retry)

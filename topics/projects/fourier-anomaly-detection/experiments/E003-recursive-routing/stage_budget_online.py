"""R123. One config per preflight or full proof. This file never releases a card."""
import argparse

from budget_rgb_verify import PRIOR,STAGE,DOC,CODE,LEVELS,SMALL,ARMS
from configure import setup
from verify_run import state_for


def stage(name,level,prev=None,retry=None):
    assert (level=="smoke")==(prev is None)
    data=[state_for(tag)[1]["config"] for tag in ("R94","R03")]
    ext=dict.fromkeys(ARMS,"budget_online")
    ext[SMALL]="reduced"
    setup(name,PRIOR+([prev] if prev else []),ARMS,decision=DOC,
          round_id="R123",stage=STAGE,level=level,workers=6 if level=="smoke" else 8,
          samples=LEVELS[level],extension="budget_online",extensions=ext,
          extra=CODE+data[0]["code"]+data[1]["code"],assets=data[0]["assets"]+data[1]["assets"],
          audit=level!="complete",k=192,repeat_parent=prev,
          amount=1_500_000_000 if level=="complete" else 100_000_000,
          cpu_parents=["D01","D22","G66","S109","D109j"],**({"retry_parent":retry} if retry else {}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("level",choices=list(LEVELS))
    p.add_argument("--prev")
    p.add_argument("--retry")
    stage(**vars(p.parse_args()))

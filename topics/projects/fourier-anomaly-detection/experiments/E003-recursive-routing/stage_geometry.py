"""Plan and paired design for R108, no task submission."""
from __future__ import annotations
import argparse

from configure import setup
from designs import P, M, FULL, ENDPOINTS, OUTPUTS, design, write
from geometry_verify import ARMS, LEVELS, spec

DECISION="records/R108.md"
SUITE=["geometry_tower.py","geometry_verify.py","stage_geometry.py","GEOMETRY_TOWER.md",
       "test_geometry_tower.py","test_geometry_verify.py","mosaic_worker.py","mosaic_tower.py",
       "mosaic_verify.py","mosaic_cues.py","test_mosaic_tower.py","configure.py","designs.py",
       "paired.py","study.py","records/R97-gpu.md"]


def stage(name,level,prev=None,retry=None):
    assert (level=="smoke")== (prev is None)
    parent=["R97"]+([prev] if prev else [])
    setup(name,parent,ARMS,round_id="R108",stage="geometry",decision=DECISION,
          samples=LEVELS[level],extra=SUITE,k=0,audit=level!="complete",size=[336,672],
          amount=1_000_000_000 if level=="complete" else 100_000_000,workers=6 if level=="smoke" else 8,
          level=level,repeat_parent=prev,axes=spec(),**({"retry_parent":retry} if retry else {}))


def comparisons():
    controls=["m97_336","m97_coarse","m97_residual","m97_392",P,M,FULL,"uniform","A192"]
    arms=[*ARMS,*controls]
    pairs=[[a,b] for j,a in enumerate(ARMS) for b in ARMS[:j]+controls]
    factors={k:[ARMS[i] for i in v] for k,v in
             dict(window_rotary=(0,4,2,6),window_lm=(0,4,1,5),rotary_lm=(0,2,1,3)).items()}
    obj=dict(arms=arms,pairs=pairs,factorials=factors,budgets={a:192 if a in (P,M,"uniform","A192") else 0 for a in arms})
    design(obj)
    return obj


def score(name="S108",parent="R108"):
    write(name+"_design",comparisons())
    tags=[parent,"R97","R01"]
    write(name,dict(name=name,kind="score-only",program="paired.py",parents=tags,pred=tags,
                    samples=ENDPOINTS,code=["STATS.md","test_paired.py","stage_geometry.py",
                    "geometry_verify.py","mosaic_verify.py"],outputs=OUTPUTS,decision=DECISION,
                    reserve_bytes=2_000_000_000,allow_extra=True,design=f"configs/{name}_design.json"))


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("name")
    q.add_argument("level",choices=[*LEVELS,"score"])
    q.add_argument("--prev")
    q.add_argument("--retry")
    opts=q.parse_args()
    if opts.level=="score":
        assert not opts.retry
        score(opts.name,opts.prev or "R108")
    else:
        stage(opts.name,opts.level,opts.prev,opts.retry)

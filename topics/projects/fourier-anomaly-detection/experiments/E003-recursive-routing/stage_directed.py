"""R105 stage construction. Dispatch and scoring remain separately registered."""
from __future__ import annotations

import argparse

from configure import setup
from designs import P, M, AP, FULL, ENDPOINTS, OUTPUTS, design, write
from control import get
from launch import FROZEN
from directed_verify import ARMS, LEVELS, spec


DECISION = "records/R105.md"
SUITE = ["directed_evidence.py","directed_model.py","directed_verify.py","stage_directed.py",
         "test_directed_model.py","test_directed_evidence.py","test_directed_verify.py","DIRECTED_EVIDENCE.md",
         "worker.py","study.py","configure.py","designs.py","paired.py"]


def stage(name, level, prev=None, retry=None):
    assert (level=="smoke")==(prev is None)
    prior = ["R01","R00c"] + ([prev] if prev else [])
    opts = {"retry_parent":retry} if retry else {}
    setup(name,prior,ARMS,decision=DECISION,round_id="R105",samples=LEVELS[level],
          extra=SUITE,k=0,stage="directed",audit=level!="complete",cache=level=="complete",
          amount=1_500_000_000 if level=="complete" else 100_000_000,
          workers=6 if level=="smoke" else 8,level=level,repeat_parent=prev,
          schedule=spec(),reference_run=get(FROZEN/"R01.json")["run_id"],**opts)


def contrasts():
    arms = [*ARMS, P, M, AP, FULL, "uniform", "A192", "ag"]
    prefix = "m105_"
    raw = [(prefix+"pos", b) for b in arms if b!=prefix+"pos"]
    raw += [(a,b) for a in ARMS for b in (P,M,FULL,"uniform")]
    raw += [(prefix+a,prefix+b) for a in ("uniform","none","abs","mass","rewind_pos")
            for b in ("pos","uniform","mass","none","pre48","pre123","pre124","rewind_mass")
            if a!=b]
    raw += [(prefix+a,prefix+b) for a,b in (
        ("lattice","pre_lattice"),("lattice","uniform"),("pre_lattice","pre48"),
        ("lattice","pre123"),("lattice","pre124"),("none","lattice"),("mass","lattice"),("abs","lattice"))]
    pairs = [list(k) for k in dict.fromkeys(raw)]
    f = dict(signed_context=["m105_rewind_mass","m105_rewind_pos","m105_mass","m105_pos"],
             geometry_context=["m105_pre48","m105_pre_lattice","m105_uniform","m105_lattice"])
    # The original coverage fields only support one-stage 192/72. R105 has its own schedule and geometry.
    obj = dict(arms=arms,pairs=pairs,factorials=f,budgets={a:0 if a in ARMS or a==FULL else 192 for a in arms})
    design(obj)
    return obj


def score(name="S105", parent="R105"):
    write(name+"_design",contrasts())
    tags = ["R01",parent]
    write(name,dict(name=name,kind="score-only",program="paired.py",parents=tags,pred=tags,
                    samples=ENDPOINTS,code=["STATS.md","test_paired.py","stage_directed.py",
                    "directed_verify.py","DIRECTED_EVIDENCE.md"],outputs=OUTPUTS,decision=DECISION,
                    reserve_bytes=2_000_000_000,allow_extra=True,design=f"configs/{name}_design.json"))


if __name__=="__main__":
    q = argparse.ArgumentParser()
    q.add_argument("name")
    q.add_argument("level",choices=[*LEVELS,"score"])
    q.add_argument("--prev")
    q.add_argument("--retry")
    opts = q.parse_args()
    if opts.level=="score":
        assert not opts.retry
        score(opts.name,opts.prev or "R105")
    else:
        stage(opts.name,opts.level,opts.prev,opts.retry)

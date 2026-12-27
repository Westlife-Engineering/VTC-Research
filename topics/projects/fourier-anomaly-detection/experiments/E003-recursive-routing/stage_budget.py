"""Create configurations only. E003 R109 based on the R69 gate and two fixed R01 actions."""
from __future__ import annotations

import argparse

import budget_source as src
import budget_anchors as anchors
import budget_effects as effects
import budget_score
from budget_verify import BOUNDS,LEVELS,locked_parent
from configure import setup
from control import E, R, get
from designs import write, OUTPUTS
from launch import FROZEN
from study import path_for


CODE=["stage_budget.py","budget_anchors.py",anchors.DOC,"budget_worker.py","budget_verify.py","budget_source.py","test_budget.py",
      "mosaic_verify.py","partition_verify.py","partition_check.py","worker.py","study.py","configure.py","designs.py"]


def setup_gpu(name,level,index,prev=None,retry=None):
    assert (level=="smoke")==(prev is None)
    parent=locked_parent()
    ranks=str(path_for(index,"out/choices.jsonl").relative_to(R))
    opts={"retry_parent":retry} if retry else {}
    setup(name,["R01","R69","TA02"]+([prev] if prev else []),anchors.RAW,normal_match=anchors.independent(),decision=src.DOC,round_id="R109",
          stage="budget",samples=LEVELS[level],k=0,level=level,audit=level!="complete",
          cache=level=="complete",reference_run=get(FROZEN/"R01.json")["run_id"],
          workers=6 if level=="smoke" else 8,amount=1_000_000_000 if level=="complete" else 100_000_000,
          bounds=BOUNDS,ranks=ranks,repeat_parent=prev,extra=parent["code"]+CODE,
          assets=parent["assets"]+[ranks],cpu_parents=[index,*parent["cpu_parents"]],**opts)


def score(name,index="D109i",parent="R109"):
    pred=["R01","R69",parent]
    write(name+"_design",budget_score.design())
    write(name,dict(name=name,kind="score-only",program="budget_score.py",parents=[*pred,index,"S01","S66","TA02"],normal_match=anchors.independent(),
                    pred=pred,samples=["A","calibration","latency_A"],index=index,decision=src.DOC,
                    code=["budget_anchors.py",anchors.DOC,"paired.py","test_paired.py","STATS.md","stage_budget.py","budget_source.py",
                          "budget_verify.py","mosaic_verify.py","test_budget.py","designs.py"],
                    design="configs/"+name+"_design.json",reserve_bytes=2_000_000_000,outputs=[*OUTPUTS,"cost.csv"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("level",choices=["index",*LEVELS,"score","effects"])
    p.add_argument("--prev")
    p.add_argument("--retry")
    p.add_argument("--index",default="D109i")
    p.add_argument("--score",default="S109")
    a=p.parse_args()
    if a.level=="index":
        write(a.name,src.config(a.name))
    elif a.level=="score":
        score(a.name,a.index,a.prev or "R109")
    elif a.level=="effects":
        write(a.name,effects.config(a.name,a.score,a.prev or "R109"))
    else:
        setup_gpu(a.name,a.level,a.index,a.prev,a.retry)

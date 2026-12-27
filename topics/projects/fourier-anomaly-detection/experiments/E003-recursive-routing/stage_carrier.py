"""Freeze A-only R110 content/layout contrasts and R111 post-selection attribution."""
from __future__ import annotations
import argparse

import carrier_source as src
from carrier_verify import ARMS, LEVELS, STUDIES, sample_names
from configure import setup
from control import R, get
from designs import write, paired, P, M, FULL, AP
from launch import FROZEN
from study import path_for

CODE=["stage_carrier.py","carrier_worker.py","carrier_verify.py","carrier_source.py","test_carrier.py",
      "partition_verify.py","partition_check.py","directed_verify.py","mosaic_verify.py","worker.py",
      "study.py","configure.py","designs.py","budget_source.py","swap_matched.py","test_swap_matched.py",
      "SWAP_MATCHED.md","support.py"]


def setup_gpu(name,study,level,index,prev=None,retry=None):
    assert (level=="smoke")==(prev is None)
    ranks=str(path_for(index,"out/layouts.jsonl").relative_to(R))
    opts={"retry_parent":retry} if retry else {}
    setup(name,["R01","R69"]+([prev] if prev else []),STUDIES[study],
          decision="records/"+study+".md",round_id=study,stage="carrier",
          samples=sample_names(study,level),k=192 if study=="R110" else 0,level=level,
          audit=level!="complete",cache=level=="complete",reference_run=get(FROZEN/"R01.json")["run_id"],
          workers=6 if level=="smoke" else 8,amount=1_000_000_000 if level=="complete" else 100_000_000,
          ranks=ranks,repeat_parent=prev,extra=CODE,assets=["manifests/support.jsonl",ranks],
          cpu_parents=[index],**opts)


def comparisons():
    r=src.R
    refs=[r,P,M,FULL,AP,"ag","uniform","X_RO_2_FO","X_OO_8_FO","ag_random_16","ag_random_16_s314159"]
    pairs=[(r,x) for x in refs[1:]]
    facts={}
    for j in (0,1):
        dm,dr=("c110_D"+str(j)+k for k in ("M","R"))
        switched="c110_T"+str(j)
        facts["D"+str(j)]=[dm,dr,M,r]
        pairs.extend([(dr,dm),(dr,r),(dm,M),(dr,M)])
        pairs.extend((switched+k,x) for k in ("","L","H") for x in refs)
        pairs.extend([(switched,switched+"L"),(switched,switched+"H"),(switched+"H",switched+"L")])
    pairs.extend((a,b) for a,b in zip(ARMS[5:],ARMS[:5],strict=True))
    return pairs,facts,[*refs,*ARMS]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("study",choices=STUDIES)
    p.add_argument("level",choices=["index",*LEVELS,"score","effects"])
    p.add_argument("--prev")
    p.add_argument("--retry")
    p.add_argument("--index",default="D110i")
    p.add_argument("--score",default="S110")
    a=p.parse_args()
    if a.level=="index":
        assert a.study=="R110"
        write(a.name,src.config(a.name))
    elif a.level=="score":
        assert a.study=="R110"
        paired(a.name,["R01","R03","R13","R69",a.prev or "R110"],src.DOC,*comparisons())
    elif a.level=="effects":
        import carrier_effects
        write(a.name,carrier_effects.config(a.name,a.study,a.index,a.prev or a.study,
                                          a.score if a.study=="R110" else None))
    else:
        setup_gpu(a.name,a.study,a.level,a.index,a.prev,a.retry)

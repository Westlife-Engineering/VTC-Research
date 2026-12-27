"""R142. One fixed, cross-donor, bidirectional intervention at the original R69 positions."""
import argparse

from configure import setup
from control import R, get
from designs import write
from launch import FROZEN
from stage_anchor_mix import CODE as MIX_CODE, HISTORY
from study import path_for

MIX = dict(smoke="R137s", regression="R137v", complete="R137")
STAGE = "anchor_dose"
ARM = "offline_142"
DOC = "records/R142.md"
FRESH = [DOC,"stage_anchor_dose.py","anchor_dose.py","test_anchor_dose.py","anchor_dose_worker.py",
         "anchor_dose_verify.py","test_anchor_dose_verify.py","anchor_dose_stats.py",
         "test_anchor_dose_stats.py","ANCHOR_DOSE_STATS.md","anchor_dose_study.py"]
CODE = MIX_CODE + FRESH


def build(name, level, prev=None, retry=None):
    assert (level=="smoke") == (prev is None)
    ranks = str(path_for("D110i","out/layouts.jsonl").relative_to(R))
    prior = ["R01","R69",HISTORY[level],MIX[level]]+([prev] if prev else [])
    setup(name,prior,["offline_142"],decision=DOC,round_id="R142",stage=STAGE,
          samples=["A" if level=="complete" else level],k=0,level=level,
          audit=level!="complete",cache=False,reference_run=get(FROZEN/"R01.json")["run_id"],
          workers=6 if level=="smoke" else 8,
          amount=dict(smoke=100_000_000,regression=250_000_000,complete=650_000_000)[level],
          ranks=ranks,repeat_parent=prev,extra=CODE,assets=["manifests/support.jsonl",ranks],
          cpu_parents=["D110i","D137j"],**({"retry_parent":retry} if retry else {}))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("level",choices=[*HISTORY,"effects"])
    p.add_argument("--prev")
    p.add_argument("--retry")
    a = p.parse_args()
    if a.level=="effects":
        import anchor_dose_study
        write(a.name,anchor_dose_study.config(a.name,a.prev or "R142"))
    else:
        build(a.name,a.level,a.prev,a.retry)

"""R137. Register one fixed-layout anchor-by-periphery replay at a time."""
import argparse

from configure import setup
from control import R, get
from designs import write
from launch import FROZEN
from study import path_for
from stage_propagation import CODE as SOURCE


HISTORY = dict(smoke="R114s", regression="R114v", complete="R114")
CODE = SOURCE + ["records/R137.md","records/R114.md","stage_anchor_mix.py","anchor_mix_worker.py",
                 "anchor_mix_verify.py","test_anchor_mix.py","anchor_mix_study.py",
                 "anchor_mix_stats.py","test_anchor_mix_stats.py","ANCHOR_MIX_STATS.md",
                 "test_propagation_stats.py","propagation_stats.py","propagation_effects.py",
                 "deletion_stats.py","deletion_study.py","swap_effects.py","paired.py","STATS.md"]


def gpu(name, level, prev=None, retry=None):
    assert (level=="smoke")==(prev is None)
    ranks=str(path_for("D110i","out/layouts.jsonl").relative_to(R))
    opts={"retry_parent":retry} if retry else {}
    setup(name,["R01","R69",HISTORY[level]]+([prev] if prev else []),["offline_137"],
          decision="records/R137.md",round_id="R137",stage="anchor_mix",
          samples=["A" if level=="complete" else level],k=0,level=level,
          audit=level!="complete",cache=False,reference_run=get(FROZEN/"R01.json")["run_id"],
          workers=6 if level=="smoke" else 8,
          amount=dict(smoke=100_000_000,regression=200_000_000,complete=500_000_000)[level],
          ranks=ranks,repeat_parent=prev,extra=CODE,assets=["manifests/support.jsonl",ranks],
          cpu_parents=["D110i"],**opts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("level",choices=[*HISTORY,"effects"])
    p.add_argument("--prev")
    p.add_argument("--retry")
    a=p.parse_args()
    if a.level=="effects":
        import anchor_mix_study
        write(a.name,anchor_mix_study.config(a.name,a.prev or "R137"))
    else:
        gpu(a.name,a.level,a.prev,a.retry)

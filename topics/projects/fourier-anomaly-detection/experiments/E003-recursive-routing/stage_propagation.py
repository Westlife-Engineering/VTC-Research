"""Generate individual entries for the frozen A-only propagation diagnostic."""
import argparse

from configure import setup
from control import R, get
from designs import write
from launch import FROZEN
from study import path_for

CODE=["stage_propagation.py","propagation_worker.py","propagation_input.py","propagation_verify.py",
      "test_propagation_input.py","test_propagation_verify.py","PROPAGATION_INPUT.md","records/D133.md",
      "carrier_worker.py","carrier_verify.py","carrier_source.py","test_carrier.py",
      "partition_verify.py","partition_check.py","directed_verify.py","mosaic_verify.py","worker.py",
      "study.py","configure.py","designs.py","budget_source.py","swap_matched.py",
      "test_swap_matched.py","SWAP_MATCHED.md","support.py"]


def gpu(name,level,index,prev=None,retry=None):
    assert (level=="smoke")==(prev is None)
    ranks=str(path_for(index,"out/layouts.jsonl").relative_to(R))
    opts={"retry_parent":retry} if retry else {}
    setup(name,["R01","R69"]+([prev] if prev else []),["offline_114"],
          decision="records/R114.md",round_id="R114",stage="propagation",
          samples=["A" if level=="complete" else level],k=0,level=level,
          audit=level!="complete",cache=False,reference_run=get(FROZEN/"R01.json")["run_id"],
          workers=6 if level=="smoke" else 8,
          amount=dict(smoke=100_000_000,regression=500_000_000,complete=2_000_000_000)[level],
          ranks=ranks,repeat_parent=prev,extra=CODE,assets=["manifests/support.jsonl",ranks],
          cpu_parents=[index],**opts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("level",choices=["smoke","regression","complete","effects"])
    p.add_argument("--prev")
    p.add_argument("--retry")
    p.add_argument("--index",default="D110i")
    a=p.parse_args()
    if a.level=="effects":
        import propagation_effects
        write(a.name,propagation_effects.config(a.name,a.index,a.prev or "R114"))
    else:
        gpu(a.name,a.level,a.index,a.prev,a.retry)

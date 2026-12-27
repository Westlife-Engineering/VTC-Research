"""R106 source-control runs. No changes to A, calibration, warmup or test partitions."""
import argparse

from configure import setup
from origin_verify import ARMS, LEVELS


SUITE = ["origin_verify.py","stage_origin.py","worker.py","study.py","configure.py","designs.py","paired.py",
         "action_matrix.py","gate_replay.py","early_fields.py","test_origin.py","reserve_normal.py",
         "split_pool.py","configs/split/normal_dev.json","test_reserve_normal.py","RESERVE_NORMAL.md"]


def stage(name,level,prev=None,retry=None):
    assert (level=="smoke")==(prev is None)
    prior = ["R01","R00c"]+([prev] if prev else [])
    opts = {"retry_parent":retry} if retry else {}
    setup(name,prior,ARMS,decision="records/R106.md",round_id="R106",samples=LEVELS[level],extra=SUITE,
          stage="origin",k=192,audit=level!="complete",amount=250_000_000 if level=="complete" else 100_000_000,
          workers=6 if level=="smoke" else 8,level=level,preflight=prev,
          cpu_parents=["D95","D96","D101f","D103","D102a"],**opts)


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("name")
    q.add_argument("level",choices=LEVELS)
    q.add_argument("--prev")
    q.add_argument("--retry")
    args=q.parse_args()
    stage(args.name,args.level,args.prev,args.retry)

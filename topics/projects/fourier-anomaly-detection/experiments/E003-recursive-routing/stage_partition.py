"""R104 fixed-budget merger intervention. Config construction only."""
from __future__ import annotations

import argparse

from configure import setup
from designs import P, M, AP, FULL, ENDPOINTS, OUTPUTS, design, write
from launch import FROZEN
from control import get
from partition_verify import ARMS, LEVELS, spec


DECISION = "records/R104.md"
SUITE = ["partition_core.py","partition_check.py","partition_verify.py","stage_partition.py",
         "test_partition_core.py","test_partition_check.py","test_partition_worker.py","test_partition_verify.py",
         "PARTITION_CORE.md","worker.py","study.py","configure.py","designs.py","paired.py"]


def stage(name, level, prev=None, retry=None):
    assert (level == "smoke") == (prev is None)
    prior = ["R01","R00c"] + ([prev] if prev else [])
    opts = {"retry_parent":retry} if retry else {}
    setup(name, prior, ARMS, decision=DECISION, round_id="R104", samples=LEVELS[level],
          extra=SUITE, k=192, stage="partition", audit=level!="complete", cache=level=="complete",
          amount=1_000_000_000 if level=="complete" else 100_000_000,
          workers=6 if level=="smoke" else 8, level=level, repeat_parent=prev,
          layouts=spec(), reference_run=get(FROZEN/"R01.json")["run_id"],
          cpu_parents=["D101f"], **opts)


def contrasts():
    arms = [*ARMS, P, M, AP, FULL, "uniform", "A192", "ag"]
    key = "m104_dp_mean"
    raw = [(key, b) for b in arms if b != key]
    raw += [(a, b) for a in ARMS for b in (P, M, "uniform", "m104_static_mean") if a != b]
    raw += [("m104_"+a+"_mean", "m104_"+a+"_medoid")
            for a in ("dp","shift","uniform","gain","risk")]
    raw += [("m104_"+a+"_"+z, "m104_"+b+"_"+z)
            for a,b in (("dp","shift"),("dp","uniform"),("dp","gain"),("gain","risk"),
                        ("risk","uniform"),("gain","uniform")) for z in ("mean","medoid")]
    pairs = [list(k) for k in dict.fromkeys(raw)]
    factors = dict(allocation_merge=["m104_shift_medoid","m104_dp_medoid","m104_shift_mean",key],
                   distortion_merge=["m104_risk_medoid","m104_gain_medoid","m104_risk_mean","m104_gain_mean"])
    obj = dict(arms=arms, pairs=pairs, factorials=factors,
               budgets={a:0 if a==FULL else 192 for a in arms})
    design(obj)
    return obj


def score(name="S104", parent="R104"):
    # All selection fields refer to M-RoPE anchors only. Members are a separate witness.
    obj = contrasts()
    write(name+"_design",obj)
    tags = ["R01",parent]
    write(name,dict(name=name,kind="score-only",program="paired.py",parents=tags,pred=tags,
                    samples=ENDPOINTS,code=["STATS.md","test_paired.py","stage_partition.py",
                    "partition_verify.py","partition_check.py","PARTITION_CORE.md"],outputs=OUTPUTS,
                    decision=DECISION,reserve_bytes=2_000_000_000,allow_extra=True,
                    design=f"configs/{name}_design.json"))


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("name")
    q.add_argument("level",choices=[*LEVELS,"score"])
    q.add_argument("--prev")
    q.add_argument("--retry")
    opts = q.parse_args()
    if opts.level == "score":
        assert not opts.retry
        score(opts.name,opts.prev or "R104")
    else:
        stage(opts.name,opts.level,opts.prev,opts.retry)

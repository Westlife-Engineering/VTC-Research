"""Registered 12-arm mixed-resolution experiment and paired controls. No dispatch."""
from __future__ import annotations

import argparse

from configure import setup
from designs import P, M, FULL, ENDPOINTS, OUTPUTS, design, write
from mosaic_verify import ARMS, LEVELS, DENSE, spec


DECISION = "records/R97-gpu.md"
SUITE = ["mosaic_cues.py","mosaic_tower.py","mosaic_verify.py","stage_mosaic.py",
         "test_mosaic_verify.py","test_mosaic_tower.py","test_mosaic_cues.py","mosaic_cue_study.py","study.py",
         "MOSAIC_TOWER.md","MOSAIC_CUES.md","records/R97.md","configure.py","designs.py","paired.py"]


def stage(name, level, prev=None, retry=None):
    prior = ["R01","R00c"] + ([prev] if prev else [])
    assert (level=="smoke") == (prev is None)
    opt = {"retry_parent":retry} if retry else {}
    if level=="complete":
        opt["cpu_parents"] = ["D97"]
    setup(name, prior, ARMS, decision=DECISION, round_id="R97", samples=LEVELS[level],
          extra=SUITE, k=0, stage="mosaic", audit=level!="complete",
          amount=1_000_000_000 if level=="complete" else 100_000_000,
          workers=6 if level=="smoke" else 8, level=level, repeat_parent=prev, size=[672,336],
          mixed=spec(), dense=DENSE, **opt)


def score(name="S97", parent="R97"):
    # The legacy selection masks are undefined for merged and rescaled visual rows.
    # k on the prediction and the separately audited tower paths carry the real counts.
    arms = [*ARMS, P, M, FULL, "uniform", "A192"]
    d = "m97_residual"
    small = "m97_336"
    raw = [(d, b) for b in arms if b != d]
    raw += [(c,b) for c in ARMS for b in ("m97_uniform","m97_392",small,P) if c!=b]
    raw += [("m97_shift","m97_blur_shift"),("m97_blur","m97_blur_shift"),
            ("m97_coarse",small),("m97_392","uniform"),("m97_392",FULL)]
    pairs = [list(k) for k in dict.fromkeys(raw)]
    obj = dict(arms=arms, pairs=pairs,
               factorials=dict(alignment_detail=["m97_blur_shift","m97_blur","m97_shift",d]),
               budgets={a:0 if a in ARMS or a==FULL else 192 for a in arms})
    design(obj)
    write(name+"_design",obj)
    tags = ["R01",parent]
    write(name,dict(name=name,kind="score-only",program="paired.py",parents=tags,pred=tags,
                    samples=ENDPOINTS,code=["STATS.md","test_paired.py","stage_mosaic.py",
                    "mosaic_verify.py","records/R97.md"],outputs=OUTPUTS,decision=DECISION,
                    reserve_bytes=2_000_000_000,allow_extra=True,design=f"configs/{name}_design.json"))


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("name")
    q.add_argument("level",choices=[*LEVELS,"score"])
    q.add_argument("--prev")
    q.add_argument("--retry")
    opts = q.parse_args()
    if opts.level == "score":
        assert not opts.retry
        score(opts.name,opts.prev or "R97")
    else:
        stage(opts.name,opts.level,opts.prev,opts.retry)

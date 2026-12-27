"""Register R126 or its diagnostic TA10 measurement. No dispatch here."""
import argparse
from configure import setup, timed_sources
from designs import write
from mask_audit_verify import (AUDIT, CPU, EXT, METHOD, PRIOR, QUALITY, STAGE, validate)
from mask_plan import ARMS, BASE, CLOCK, DOC, PAIRS, base
from stage_timing import ready
from verify_run import state_for


def build(name, stage, *, prev=None, retry=None, writer=setup):
    assert stage in ("smoke", "regression", "latency")
    assert (stage=="smoke") == (prev is None)
    clock = stage=="latency"
    ready(QUALITY)
    prior = PRIOR + ([prev] if prev else [])
    more = ["configure.py","designs.py","stage_timing.py","records/TA00.md",CLOCK]
    if clock:
        more += ["timing_devices.py","test_timing_devices.py","timing_abort.py","test_timing_abort.py",
                 "test_health.py","test_timing.py","test_timing_policy.py","HEALTH.md",
                 "timing_sensitivity.py","mask_effects.py","test_mask_effects.py","MASK_EFFECTS.md"]
    else:
        more += AUDIT
    code,assets,scales = timed_sources(prior, QUALITY, EXT, METHOD+more, [], None)
    assert not scales and "budget_clock.py" not in code
    shared = dict(extra=code, assets=assets, extensions=EXT, cpu_parents=CPU, repeat_parent=prev,
                  **({"retry_parent":retry} if retry else {}))
    if not clock:
        writer(name,prior,BASE,decision=DOC,round_id="R126",stage=STAGE,samples=[stage],audit=True,
               workers=6 if stage=="smoke" else 8,quality=QUALITY,amount=100_000_000,**shared)
        return
    ref = state_for("TA05")[1]["config"]
    writer(name,prior,ARMS,decision=CLOCK,stage="latency",samples=["latency_warm","latency_A"],workers=1,
           quality={a:QUALITY[base(a)] for a in ARMS},pool="latency_A",passes=2,warmup=10,
           targets=[],frozen_scales={},device_priority=ref["device_priority"],health_policy="paired-events-v1",
           amount=500_000_000,**shared)


def scores(name, event, report):
    import mask_effects, timing_sensitivity
    root,f,s = state_for(name)
    assert s["status"] == "verified"
    validate(f["config"],f)
    write(event, timing_sensitivity.config(name,event,PAIRS,CLOCK))
    write(report, mask_effects.config(report,name,event))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("stage",choices=["smoke","regression","latency","scores"])
    p.add_argument("--prev")
    p.add_argument("--retry")
    p.add_argument("--event",default="DTA10e")
    p.add_argument("--report",default="D126j")
    o=p.parse_args()
    if o.stage=="scores":
        assert not o.prev and not o.retry
        scores(o.name,o.event,o.report)
    else:
        build(o.name,o.stage,prev=o.prev,retry=o.retry)

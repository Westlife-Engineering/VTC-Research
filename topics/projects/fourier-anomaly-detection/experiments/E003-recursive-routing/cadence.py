"""Single preregistered fixed-idle alternative. Never change any measured interval."""
from __future__ import annotations
import time

IDLE_NS=500_000_000


def prepare(config):
    if "idle_before_ns" not in config:
        return 0
    assert config["idle_before_ns"]==IDLE_NS and config["stage"]=="latency"
    assert config["cadence_record"]=="records/T-cadence.md"
    assert "cadence.py" in config["code"] and config["cadence_record"] in config["code"]
    return IDLE_NS


def pause(nanoseconds):
    if not nanoseconds:return
    assert nanoseconds==IDLE_NS
    limit=time.monotonic_ns()+IDLE_NS
    while True:
        left=limit-time.monotonic_ns()
        if left<=0:break
        time.sleep(left/1e9)


def verify(readings,config):
    """Every cooling interval must precede both the opening sample and t0."""
    interval=prepare(config)
    if not interval:return {}
    count=len(readings)//2-1
    assert len(readings)==2*count+2 and count>0
    observed=[]
    for j in range(count):
        before=readings[2*j+1];prior=readings[2*j]
        assert before["seq"]==2*j+1 and prior["seq"]==2*j
        duration=before["mono_ns"]-prior["mono_ns"]
        assert duration>=interval
        observed.append(duration)
    return dict(requests=count,idle_before_ns=interval,lower_gap_ns=min(observed),
                upper_gap_ns=max(observed),effective_span_ms=(readings[-1]["mono_ns"]-readings[0]["mono_ns"])/1e6)

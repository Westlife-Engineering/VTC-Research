"""Retry rejected health-only timing attempts, with the same scientific conditions."""
from control import E,R,get,sha
from designs import write
from verify_run import state_for
from timing_devices import qualify
from health import COUNTERS,THERMAL,REJECT,verify,HealthError
from timing_abort import fail_on_flag
from verify_run import readlines


def hardware(failure,samples,expected):
    """Recreate the specific health failure. Neither lost occupancy nor reset is retryable here."""
    assert failure["status"]=="rejected" and samples
    if failure["reason"]=="instantaneous hardware, thermal or power-brake flag":
        assert failure["flags"]==1 and failure["samples"]==len(samples)
        assert all(not (r["reasons"]&REJECT) for r in samples[:-1])
        try:
            fail_on_flag(samples[-1])
        except HealthError as error:
            assert failure==error.summary
            return
    elif failure["reason"]=="hardware slowdown, thermal or power brake":
        delta=failure["delta_us"]
        assert set(delta)==set(COUNTERS) and min(delta.values())>=0
        assert failure["flags"]>0 or any(delta[k]>0 for k in THERMAL)
        try:
            verify(samples,failure["uuid"],failure["pid"],expected_requests=expected)
        except HealthError as error:
            assert failure==error.summary
            return
    raise AssertionError("no reproducible hardware rejection")


def retry(parent,name,reason_doc):
    root,f,s=state_for(parent)
    cfg=f["config"]
    assert s["status"]=="failed" and cfg["stage"]=="latency"
    path=root/"attempt-001/shard-00/health.json"
    failure=get(path)
    from timing_schedule import POOLS
    expected=len(cfg["arms"])*(cfg["warmup"]+cfg["passes"]*POOLS[cfg["pool"]])
    hardware(failure,list(readlines(path.parent/"health.jsonl")),expected)
    assert failure["uuid"]==get(path.parent/"launch.json")["card"]["uuid"]
    assert failure["pid"]==get(path.parent/"pid.json")["pid"]
    assert failure["uuid"] not in cfg.get("rejected_devices",[])
    if "idle_before_ns" in cfg:
        assert all(sha(E/k)==h for k,h in f["code"].items())
    assert not get(path.parent/"error.json")["oom"]
    assert get(E/"results/runs"/(root.name+".json"))["status"]=="failed"
    telemetry=R/"provenance/loaded-health-pre-T00a.jsonl"
    blocked=[*cfg.get("rejected_devices",[]),failure["uuid"]]
    report=qualify(telemetry,blocked)
    gpu=state_for("R04")
    assert report["run"]==gpu[0].name
    for file,key in (("health.py","health.py"),("timing.py","timing.py"),
                     ("timing_schedule.py","timing_schedule.py")):
        if file=="timing.py" and parent=="T00b":
            # The only new paths between an accepted and a rejected pass are
            # import + fail-fast, outside all measured windows. Verify old bytes.
            import hashlib
            before=(E/file).read_bytes().replace(b"from timing_abort import fail_on_flag\n",b"").replace(
                b"        fail_on_flag(v)\n",b"")
            assert hashlib.sha256(before).hexdigest()==f["code"][key]
        else:
            assert sha(E/file)==f["code"][key]
    extra=["timing_devices.py","test_timing_devices.py","timing_retry.py",cfg["decision"],
           "timing_abort.py","test_timing_abort.py","test_timing_retry.py","test_health.py","records/T00c.md"]
    if "timing_abort.py" in f["code"]:
        assert f["code"]["timing_abort.py"]==sha(E/"timing_abort.py")
    inputs=[str(p.relative_to(R)) for p in (path,telemetry,path.parent/"error.json",path.parent/"health.jsonl")]
    inputs.append("logs/early-check-01.log")
    write(name,dict(cfg,name=name,parents=cfg["parents"]+[parent],retry_of=parent,
                    decision=reason_doc,device_priority=report["priority"],rejected_devices=blocked,
                    device_basis=report,code=sorted(set(cfg["code"]+extra)),
                    assets=sorted(set(cfg["assets"]+inputs))))

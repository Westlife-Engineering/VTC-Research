"""The single pre-registered TA12 comparison. No dispatch or eligibility override."""
import argparse
from configure import setup,timed_sources
from control import E,get,sha,lock
from designs import write
from stage_timing import ready
from study import path_for,info
from verify_run import state_for
import depth_plan as d
import depth_timing as t
import packed_plan as p

CORE = ["depth_plan.py","depth_model.py","directed_model.py","directed_evidence.py",
        "depth_source.py","frontend.py","DEPTH_MODEL.md"]
CODE = CORE+[d.DOC,t.DOC,"depth_timing.py","stage_depth_clock.py","depth_clock.py","test_depth_timing.py",
    "packed_plan.py","timing_budget_evidence.py","timing_path_budget.py","timing_path_overlap.py",
    "timing_path_more.py","timing_paths.py","timing_schedule.py","timing_verify.py","timing_devices.py",
    "timing_abort.py","test_timing_abort.py","test_timing_devices.py","test_timing_policy.py",
    "timing.py","test_timing.py","test_health.py","overlap_check.py","overlap_verify.py","overlap_path.py",
    "online.py","simple_medoid.py","stage_timing.py","study.py","records/TA00.md","health.py","cadence.py",
    "HEALTH.md","paired.py","designs.py","configure.py","clock_effects.py","timing_sensitivity.py",
    "TIMING_SENSITIVITY.md","test_timing_sensitivity.py","reference_tables.py","review_tables.py","tables.py"]
PRIOR = ["R01","R03","R94","TA10"]


def trigger(job,score,effect):
    root,src,status = state_for(job)
    assert status["status"]=="verified" and sha(root/"review.json")==status["receipt"]
    assert src["config"]["stage"]==d.STAGE and src["config"]["level"]=="complete"
    assert src["config"]["samples"]==["A","calibration"] and src["config"]["arms"]==d.ARMS
    assert src["config"]["round"]=="R139"
    assert src["config"]["decision"]==d.DOC and src["decision_hash"]==sha(E/d.DOC)
    for k in CORE:
        assert src["code"][k]==sha(E/k),k
    for tag,program,last in ((score,"paired.py",[job]),(effect,"depth_effects.py",[job,score])):
        _,f,_,_ = info(tag)
        cfg=f["config"]
        assert cfg["program"]==program and cfg["parents"]==d.PARENTS+["R105",*last]
        assert f["receipts"][job]==status["receipt"]
        if tag==effect:
            assert f["receipts"][score]==info(score)[2]["receipt"]
    s=get(path_for(score,"out/summary.json"))
    est=get(path_for(effect,"out/summary.json"))
    assert (s["split"],s["seed"],s["resamples"])==("A",42,2000)
    assert est["split"]=="A" and est["verified"]==len(d.PAIRS) and est["images"]==12221
    assert s["design"]["arms"]==d.NAMES and s["design"]["pairs"]==[list(v) for v in d.PAIRS]
    return t.choice(s["pairs"])


def devices():
    return state_for("TA10")[1]["config"]["device_priority"]


def quality(n,job):
    return {a:p.NATIVE.get(a,job) for a in t.roster(n)}


def validate(cfg):
    job = cfg["depth_job"]
    assert cfg["cpu_parents"][:-2]==p.CPU
    selected = trigger(job,*cfg["cpu_parents"][-2:])
    assert selected and list(selected)==cfg["trigger"]
    n = selected[1]
    assert cfg["stage"]=="latency" and cfg["samples"]==["latency_warm","latency_A"]
    assert cfg["pool"]=="latency_A" and cfg["health_policy"]=="paired-events-v1"
    assert cfg["decision"]==t.DOC and cfg["quality"]==quality(n,job) and cfg["arms"]==t.roster(n)
    assert cfg["requires"]==PRIOR+[job] and cfg["extensions"]==p.EXT and not cfg["extension"]
    assert cfg["k"]==192 and cfg["size"]==672 and cfg["cache"]=="pinned_host" and cfg["max_workers"]==1
    assert cfg["warmup"]==10 and cfg["passes"]==2 and cfg["device_priority"]==devices()
    assert not any(cfg.get(k) for k in ("cache_run","audit","write_cache","reuse_index",
                                      "rejected_devices","frozen_scales","targets"))
    assert set(CODE)<=set(cfg["code"])
    assert not {"mask_clock.py","budget_clock.py","packed_clock.py"}.intersection(cfg["code"])
    for tag in cfg["requires"]:
        _,f,st=state_for(tag)
        old=f["config"]
        assert st["status"]=="verified"
        assert all(old[k]==cfg[k] for k in ("model","backend","size","readout","dtype","tf32"))
        if tag=="TA10":
            for k in ("online.py","overlap_path.py","reduced.py","frontend.py"):
                assert f["code"][k]==sha(E/k)


def build(name,job,score,effect,retry=None):
    ready(p.NATIVE)
    chosen = trigger(job,score,effect)
    if chosen is None:
        raise ValueError("no parent passed the TA12 trigger")
    n = chosen[1]
    prior = PRIOR+[job]
    code,assets,scales = timed_sources(prior,p.NATIVE,p.EXT,CODE,[],None)
    assert not scales
    setup(name,prior,t.roster(n),decision=t.DOC,stage="latency",samples=["latency_warm","latency_A"],
          extra=code,assets=assets,extensions=p.EXT,cpu_parents=p.CPU+[score,effect],
          depth_job=job,trigger=list(chosen),quality=quality(n,job),workers=1,pool="latency_A",
          passes=2,warmup=10,targets=[],frozen_scales={},device_priority=devices(),
          health_policy="paired-events-v1",amount=500_000_000,
          **({"retry_parent":retry} if retry else {}))


def scored(tag):
    _,f,st=state_for(tag)
    assert st["status"]=="verified"
    cfg=f["config"]
    validate(cfg)
    return cfg["trigger"][1]


def export(event,tag):
    from reference_tables import Export
    from review_tables import subset
    n=scored(tag)
    ex=Export(event)
    s=ex.source(event,"summary.json")
    assert s["tag"]==tag and s["source"]==state_for(tag)[0].name
    assert s["design"]["arms"]==t.roster(n) and s["design"]["pairs"]==t.pairs(n)
    assert s["quality_matches"]==1400 and s["health"]["policy"]=="paired-events-v1"
    h=s["health"]
    ex.add("overview",[dict(run=s["source"],depth=n,device=h["uuid"],measurements=2800,
        flagged=s["warned_requests"],warm_flagged=s["warned_warm"],flag_readings=h["flags"],
        thermal_delta=h["thermal_delta"],quality_matches=s["quality_matches"])])
    subset(ex,event,"pairs")
    subset(ex,event,"arms",lambda r:r["direction"] in ("both","warm") and r["condition"]=="all")
    subset(ex,event,"warnings",lambda r:r["direction"]=="both")
    alarms=ex.source(event,"events.csv")
    assert len(alarms)==h["flags"]
    if 0<len(alarms)<=160:
        fields=("edge","request","arm","pass_id","utc","temperature","sm","power_mw","masked","ms")
        ex.add("boundaries",({k:r[k] for k in fields} for r in alarms))
    ex.end()


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("mode",choices=["latency","scores","export"])
    a.add_argument("--job",default="R139")
    a.add_argument("--score",default="S139")
    a.add_argument("--effects",default="D139j")
    a.add_argument("--event",default="DTA12e")
    a.add_argument("--retry")
    opts=a.parse_args()
    if opts.mode=="latency":
        build(opts.name,opts.job,opts.score,opts.effects,opts.retry)
    elif opts.mode=="scores":
        import timing_sensitivity
        write(opts.event,timing_sensitivity.config(opts.name,opts.event,t.pairs(scored(opts.name)),t.DOC))
    else:
        with lock("timing",shared=True):
            export(opts.event,opts.name)

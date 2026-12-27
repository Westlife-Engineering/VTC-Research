"""Register R138 and the six-arm TA11 comparison. No implicit dispatch."""
import argparse

from configure import setup, timed_sources
from control import E
from designs import OUTPUTS, ENDPOINTS, write
from paired import design
import packed_plan as p
from stage_timing import ready
from verify_run import state_for


PRIOR = ["R01","R03","R94","TA10"]
STAGE = "packed_query"
LEVELS = {"smoke":["smoke"],"regression":["regression"],"complete":ENDPOINTS}
SHARED = ["packed_clock.py","packed_plan.py","packed_window.py","packed_checks.py","packed_verify.py",
          "test_packed_window.py","test_packed_checks.py","PACKED_WINDOW.md","stage_packed.py",
          "mask_plan.py","mask_reuse.py","mask_checks.py","timing_budget_evidence.py","timing_path_budget.py",
          "timing_path_overlap.py","timing_path_more.py","timing_paths.py","timing_verify.py","timing_schedule.py",
          "overlap_check.py","overlap_verify.py","overlap_path.py","online.py","frontend.py","study.py",
          "stage_timing.py","records/TA00.md","cadence.py","health.py","simple_medoid.py","reduced.py","paired.py","designs.py","configure.py",
          p.DOC,p.CLOCK,"PACKED_TIMES.md"]
WORKER = ["packed_worker.py","worker.py"]
CLOCK = ["timing_devices.py","test_timing_devices.py","timing_abort.py","test_timing_abort.py",
         "test_health.py","test_timing.py","test_timing_policy.py","HEALTH.md","timing.py","packed_times.py","test_packed_times.py","mask_effects.py",
         "clock_effects.py","timing_sensitivity.py","test_timing_sensitivity.py","mask_export.py",
         "TIMING_SENSITIVITY.md","tables.py","reference_tables.py","review_tables.py"]


def build(name, level, prev=None, retry=None):
    clock = level=="latency"
    ready(p.NATIVE)
    assert (level=="smoke") == (prev is None)
    prior = PRIOR + ([prev] if prev else [])
    code,assets,scales = timed_sources(prior,p.NATIVE,p.EXT,SHARED+(CLOCK if clock else WORKER),[],None)
    assert not scales and not {"mask_clock.py","budget_clock.py"}.intersection(code)
    share = dict(extra=code,assets=assets,extensions=p.EXT,repeat_parent=prev,level=level,
                 cpu_parents=p.CPU+(["S138","D138j"] if clock else []),
                 **({"retry_parent":retry} if retry else {}))
    if clock:
        setup(name,prior,p.ARMS,decision=p.CLOCK,stage="latency",samples=["latency_warm","latency_A"],
              quality=p.parents(prev),workers=1,pool="latency_A",passes=2,warmup=10,targets=[],
              frozen_scales={},device_priority=state_for("TA10")[1]["config"]["device_priority"],
              health_policy="paired-events-v1",amount=500_000_000,**share)
    else:
        setup(name,prior,p.QUALITY,decision=p.DOC,round_id="R138",stage=STAGE,
              samples=LEVELS[level],workers=6 if level=="smoke" else 8,quality=p.NATIVE,
              amount=dict(smoke=100_000_000,regression=400_000_000,complete=1_500_000_000)[level],
              audit=level!="complete",**share)


def score(name,job):
    # All-row configurations conventionally store an empty selected list.
    arms = [*p.BASE,*p.QUALITY]
    pairs = [[p.packed(a),a] for a in p.BASE]
    pairs.extend([[group[i],group[j]] for group in (p.BASE,p.QUALITY) for i,j in ((0,1),(0,2),(2,1))])
    obj=dict(arms=arms,pairs=pairs,factorials={},budgets={a:0 if a in ("Full",p.packed("Full")) else 192 for a in arms})
    design(obj)
    write(name+"_design",obj)
    pred=PRIOR[:3]+[job]
    write(name,dict(name=name,kind="score-only",program="paired.py",parents=pred,pred=pred,timing=[],
                    samples=ENDPOINTS,code=["STATS.md","test_paired.py","packed_plan.py","stage_packed.py"],
                    outputs=OUTPUTS,decision=p.DOC,reserve_bytes=2_000_000_000,allow_extra=True,
                    design=f"configs/{name}_design.json"))


def scores(tag,event="DTA11e",report="D138t"):
    from packed_verify import validate
    import packed_times, timing_sensitivity
    _,f,s = state_for(tag)
    assert s["status"]=="verified"
    validate(f["config"],f)
    write(event,timing_sensitivity.config(tag,event,p.PAIRS,p.CLOCK))
    write(report,packed_times.config(report,tag,event))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("level",choices=[*LEVELS,"latency","score","drift","scores"])
    a.add_argument("--prev")
    a.add_argument("--retry")
    opt=a.parse_args()
    if opt.level=="score":
        score(opt.name,opt.prev or "R138")
    elif opt.level=="drift":
        import packed_drift
        write(opt.name,packed_drift.config(opt.name,opt.prev or "R138","S138"))
    elif opt.level=="scores":
        scores(opt.name)
    else:
        build(opt.name,opt.level,opt.prev,opt.retry)

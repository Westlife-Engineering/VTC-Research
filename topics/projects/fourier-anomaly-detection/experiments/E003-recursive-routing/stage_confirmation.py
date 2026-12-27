"""Build the A regressions or freeze the unique CB01 roster. No B reads."""
from __future__ import annotations

from pathlib import Path
import sys

from control import E,R,get,sha,digest,lock
from confirmation_gate import MARK,END,ROLES,HIDDEN,open_frozen
from designs import write, FULL, P, M, AP
from launch import FROZEN,SPLIT,SPLIT_SHA
from qualification import publish, spec, ANCHORS
from study import path_for
from verify_run import state_for

DOC="records/CB01.md"
COMMON=["close_confirmation.py","test_qualification.py","confirmation_gate.py","confirmation_score.py","confirmation_stats.py","confirmation_worker.py",
        "confirmation_verify.py","confirmation_report.py","confirmation_replay.py","stage_confirmation.py",
        "test_confirmation_gate.py","test_confirmation_score.py","test_confirmation_stats.py",
        "test_confirmation_replay.py","qualification.py","CONFIRMATION_SCORE.md","CONFIRMATION_STATS.md",
        "timing_sensitivity.py","test_timing_sensitivity.py","clock_effects.py","TIMING_SENSITIVITY.md",
        "timing_path_more.py","timing_path_overlap.py","overlap_verify.py","overlap_check.py","mosaic_verify.py",
        "runio.py","verify_run.py","worker.py","study.py","launch.py","control.py","env.sh",
        "research_limit.py","paired.py","test_paired.py","STATS.md","designs.py","timing.py"]
CONFIG="configs/SCB01_design.json"


def design(arms,chosen,parent):
    assert chosen!=parent and chosen in arms and parent in arms and set(ANCHORS)<=set(arms)
    assert len(set(arms))==len(arms)
    requests=[(a,b) for a in arms for b in (FULL,P,M) if a!=b]
    requests.extend((chosen,a) for a in arms if a!=chosen)
    return dict(arms=arms,timed_arms=arms,pairs=[list(x) for x in dict.fromkeys(requests)],
                budgets={a:0 if a==FULL or a.startswith("resize") else 192 for a in arms},factorials={})


def selected(tag,replay):
    assert tag in ("TA03","TA05") and not MARK.exists() and not END.exists()
    assert sha(SPLIT)==SPLIT_SHA
    outcome=publish(tag,save=False)
    assert outcome==get(E/f"results/Q{tag}/decision.json")
    if not outcome["ranking"]:
        raise ValueError("A has no eligible candidate, B remains sealed")
    if tag=="TA05":
        previous=publish("TA03",save=False)
        assert previous==get(E/"results/QTA03/decision.json") and not previous["ranking"]
    winner=outcome["ranking"][0]
    root,f,state=state_for(tag)
    cfg=f["config"]
    assert state["status"]=="verified" and cfg["health_policy"]=="paired-events-v1"
    assert f["environment"]==sha(R/"provenance/assets.json")
    assert not any(cfg.get(k) for k in ("rejected_devices","idle_before_ns","cache_run","write_cache","audit"))
    score=path_for("S"+tag,"out/summary.json")
    replay_file=path_for(replay,"out/summary.json")
    audited=get(replay_file)
    assert all(audited[x] for x in ("exact_summary","exact_details","exact_cases"))
    assert audited["hashes"]["summary.json"]==sha(score) and audited["timing"]==tag
    assert audited["kernel"]==sha(E/"confirmation_score.py") and audited["paired"]==sha(E/"paired.py")
    scale=cfg["frozen_scales"][winner]
    entry=spec(tag,winner,scale,get(score))
    profile,=(r for r in outcome["reports"] if r["candidate"]==winner)
    assert entry["parent_progress"]==profile["parent_progress"] and entry["merger_progress"]=="tiny"
    assert profile["point_pass"] and all(r["point_pass"] for r in profile["progress"] if r["selected"])
    required={winner,entry["parent"],*ANCHORS,scale["chosen"]}
    arms=[a for a in cfg["arms"] if a in required]
    assert set(arms)==required
    d=design(arms,winner,entry["parent"])
    # Match the online computation recorded before the B access hook was installed.
    glue={"control.py","launch.py","partial_hold.py","study.py","runio.py","verify_run.py",
          "timing.py","timing_verify.py","configure.py"}
    for name,h in f["code"].items():
        if name not in glue:
            assert sha(E/name)==h,name
    assert all(sha(path)==h for path,h in f["assets"].items())
    base=dict(version=1,batch="B01",candidate=winner,entry=entry,ranking=outcome["ranking"],split=SPLIT_SHA,
              environment=sha(R/"provenance/assets.json"),development=tag,run=root.name,receipt=state["receipt"],
              scale=scale,development_score=sha(score),admission=sha(E/f"results/Q{tag}/decision.json"),
              replay=replay,replay_hash=sha(replay_file),design=d,
              calibration_hash=get(SPLIT)["files"]["calibration.jsonl"]["sha256"],
              locks={k:get(SPLIT)["files"][k+".jsonl"] for k in HIDDEN})
    return dict(**base,key=digest(base)),f


def configs(base,f):
    t=f["config"]
    d=base["design"]
    arms=d["arms"]
    tag=base["development"]
    a=base["candidate"]
    refs={k:t["quality"][k] for k in arms}
    sources=list(dict.fromkeys(refs.values()))
    # Inherit exactly the development timing implementation and pinned source assets.
    # Explicitly include all verification modules, including the one-off admission checks.
    code=sorted(set(COMMON+t["code"]+[DOC,"PLAN.md","records/TA00.md","configs/ledger_b01.csv",CONFIG]))
    # Merely importing the R94 offline checks does not enable their path on the earlier TA03 roster.
    common=dict(round="CB01",development=tag,comparison=refs,arms=arms,code=code,decision=DOC,
                extensions={k:v for k,v in t["extensions"].items() if k in arms},confirmation=base["key"],
                cpu_parents=[base["replay"],"S"+tag,"D"+tag+"e"],targets=[],
                frozen_scales={a:base["scale"]})
    result={}
    for name,level,previous,role in (("CB01s","smoke",None,"smoke"),("CB01v","regression","CB01s","regression"),
                                     ("CB01q","complete","CB01v","B")):
        parent=[tag,*sources]+([previous] if previous else [])
        c={**t,**common,"name":name,"stage":"confirmation","level":level,"previous":previous,
           "samples":[role],"parents":parent,"requires":parent,"max_workers":6 if role=="smoke" else 8,
           "reserve_bytes":500_000_000 if role=="B" else 100_000_000}
        for k in ("device_priority","health_policy","quality","pool","warmup","passes"):
            del c[k]
        result[name]=c
    for suffix in ("","r"):
        name="CB01t"+suffix
        prior=[tag,"CB01q"]
        c={**t,**common,"name":name,"pool":"latency_B","quality":dict.fromkeys(arms,"CB01q"),
           "samples":ROLES[name],"requires":prior,"parents":prior,"reserve_bytes":500_000_000}
        if suffix:
            c.update(retry_parent="CB01t",parents=prior+["CB01t"])
        result[name]=c
        score="SCB01"+suffix
        result[score]=dict(name=score,kind="score-only",program="confirmation_report.py",decision=DOC,
             development=tag,comparison=refs,confirmation=base["key"],entry=base["entry"],seed=42,resamples=2000,
             parents=["CB01q",name,*sources,"S"+tag,base["replay"]],pred=["CB01q",*sources],timing=[name],
             samples=ROLES[score],code=[k for k in code if k!=CONFIG],design=CONFIG,reserve_bytes=3_000_000_000,
             outputs=["summary.json","details.json","cases.jsonl","audit.json","decision.json",
                      "pairs.csv","arms.csv","warnings.csv","events.csv","health.json"])
    return result


def finish(base,f,jobs):
    assert not MARK.exists() and not END.exists()
    files=set(COMMON+["PLAN.md",DOC,"ROUND.md",CONFIG,f"results/Q{base['development']}/decision.json"])
    if base["development"]=="TA05":
        files.add("results/QTA03/decision.json")
    for name,c in jobs.items():
        files.add("configs/"+name+".json")
        files.update(c["code"])
        assert get(E/f"configs/{name}.json")==c
    trials={}
    for name,n in (("CB01s",6),("CB01v",72)):
        root,job,status=state_for(name)
        assert status["status"]=="verified" and status["receipt"]==sha(root/"review.json")
        assert job["config"]==jobs[name]
        assert job["assets"]==f["assets"] and job["environment"]==f["environment"]
        assert all(sha(E/k)==v for k,v in job["code"].items())
        assert all(sha(k)==v for k,v in job["assets"].items())
        log=get(root/"review.json")["details"]
        assert log["images"]==n and log["A_quality_matches"]==n*len(base["design"]["arms"])
        trials[name]=dict(run=root.name,receipt=status["receipt"])
    commands={k:("source env.sh && \"$PY\" -B -u study.py configs/"+k+".json" if k.startswith("S") else
                 f'source env.sh && "$PY" -B -u launch.py freeze configs/{k}.json && "$PY" -B -u launch.py check {k}'
                 f' && (rc=0; "$PY" -B -u launch.py dispatch {k} || rc=$?; '
                 f'"$PY" -B -u verify_run.py {k} && test "$rc" -eq 0)') for k in ROLES}
    seal=dict(**base,files={k:sha(E/k) for k in sorted(files)},
              configs={k:digest(jobs[k]) for k in ROLES},commands=commands,trials=trials,assets=f["assets"])
    return open_frozen(seal)


if __name__=="__main__":
    action,tag=sys.argv[1:3]
    assert action in ("prepare","freeze")
    with lock("timing",shared=True):
        base,f=selected(tag,sys.argv[3] if len(sys.argv)>3 else "D"+tag+"c")
        jobs=configs(base,f)
        if action=="prepare":
            write("SCB01_design",base["design"])
            for name,c in jobs.items():
                write(name,c)
            print("A regressions prepared",base["candidate"],base["design"]["arms"])
        else:
            print("B opening record",finish(base,f,jobs))

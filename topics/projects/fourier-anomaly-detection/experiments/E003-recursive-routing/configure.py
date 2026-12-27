"""Materialize named GPU configs only. Freezing and handover are separate operations."""
from pathlib import Path
from control import E,R,get,sha
from launch import FROZEN
from designs import FULL,P,M,AP,write,paired
from study import path_for


def setup(name,prior,arms,*,decision,round_id=None,samples=None,extension=None,extra=(),assets=(),
          k=192,stage="inference",cache=False,audit=False,amount=500_000_000,workers=8,**kwargs):
    base=get(E/"configs/R01.json")
    parent=list(prior)
    sources=base["code"]+list(extra)
    required=base["assets"]+list(assets)
    if cache:
        cache_name="R01" if cache is True else cache
        cache_id=get(FROZEN/(cache_name+".json"))["run_id"]
        assert cache_name in parent
    else:
        cache_id=None
    if extension:
        sources.append(extension+".py")
    cfg=dict(base,stage=stage,name=name,arms=arms,samples=samples or ["A","calibration"],
             decision=decision,parents=parent,requires=parent,round=round_id or name,
             extension=extension,cache_run=cache_id,audit=audit,write_cache=False,k=k,
             code=sorted(set(sources)),assets=sorted(set(required)),reserve_bytes=amount,
             max_workers=workers,**kwargs)
    if stage=="latency": cfg["cache"]="pinned_host"
    if stage=="resize": cfg["size"]=cfg.pop("direct_sizes")
    assert len(set(arms))==len(arms) and arms and not (cache and audit)
    assert samples!=["smoke"] or workers<=6
    if cfg.get("retry_parent"):
        assert cfg["retry_parent"] not in cfg["requires"]
        cfg["parents"]=[*cfg["parents"],cfg["retry_parent"]]
    write(name,cfg)


def shuffle():
    src=path_for("D01s","out/shuffle.json")
    asset=str(src.relative_to(R))
    setup("R01s",["R01"],["shuffle"],decision="records/R01.md",round_id="R01",cache=True,
          extra=["shuffle_risk.py","SHUFFLE.md","arm_checks.py","study.py"],assets=[asset,str(src.parent.parent.relative_to(R)/"receipt.json")],
          shuffle=asset,permutation_parent=src.parent.parent.name,check_arms=True,cpu_parents=["D01s"])


def timed_sources(prior,quality,extensions,extra,assets,scales):
    """Resolve online code and scientific assets from the quality passes, never place queries in timing inputs."""
    code=set(extra); locked=set(assets); frozen_scales={}
    for alias,tag in (quality or {}).items():
        parent=get(FROZEN/(tag+".json"))
        source=parent["config"]
        assert alias in source["arms"] and source["stage"] in ("inference","resize","overlap")
        if source["stage"]=="overlap":
            from overlap_verify import ARMS as schedule_arms
            assert source["round"]=="R94" and source["level"]=="complete"
            assert alias in schedule_arms and source["arms"]==schedule_arms
            assert source["extension"]==extensions[alias]=="overlap_path"
        if alias in extensions:
            assert source["extension"]==extensions[alias]
        for path,h in parent["code"].items():
            if path in ("worker.py","control.py","launch.py","verify_run.py","arm_checks.py","runio.py","partial_hold.py",
                        "study.py","reuse.py","resize_worker.py","historical.py") or path.startswith("test_"):
                continue
            # R69 archived the A-only Markdown/CSV exporter. The sole renderer
            # change permits an explicit split in post-run tables. Keep both
            # historical digests pinned and archive today's exact source too.
            if path=="tables.py" and h=="cea41ff03a5036ac3ec71d7be3e20e3654b9885652814cedce131e3358e789c9":
                assert sha(E/path)=="066c97aa1c36e5f20dddc39117acbb3a9d57d5a563505c1f8af16f714418d6c1"
            elif path=="configure.py" and h=="aff3adc55d6792bebacf197c22a0d3ebd805b95ea5553dff65e06da90f7920e7":
                # R94 froze this config writer before the renderer check above.
                assert (E/path).resolve()==Path(__file__).resolve()
            else:
                assert sha(E/path)==h,path
            code.add(path)
        for path,h in parent["assets"].items():
            rel=str(Path(path).relative_to(R))
            if rel.endswith(".sqlite") or rel.startswith("logs/"):
                continue
            assert sha(path)==h
            locked.add(rel)
    for target,tag in (scales or {}).items():
        from verify_run import state_for
        root,job,st=state_for(tag)
        assert tag in prior and st["status"]=="verified" and job["config"]["pool"]=="scale"
        path=root/"summary.json"
        assert sha(path)==get(root/"review.json")["details"]["time_summary"]
        val=get(path)["scale"][target]
        assert val["chosen"] in quality and target in quality
        frozen_scales[target]=dict(source=tag,**val)
        locked.add(str(path.relative_to(R)))
    code.update(value+".py" for value in extensions.values())
    return sorted(code),sorted(locked),frozen_scales


def timer(name,prior,arms,decision,*,pool="scale",quality=None,targets=None,extensions=None,
          extra=(),assets=(),k=192,scales=None,device_priority=None,rejected_devices=(),idle_before_ns=None,retry_parent=None,health_policy=None):
    assert pool in ("scale","latency_A")
    if pool=="latency_A":
        assert quality and set(quality)==set(arms) and set(quality.values())<=set(prior)
    else:
        assert targets and set(targets)<=set(arms) and {FULL,"resize616","resize532"}<=set(arms)
    assert not extensions or set(extensions)<=set(arms)
    extra,assets,scale_ref=timed_sources(prior,quality,extensions or {},extra,assets,scales)
    opt={"frozen_scales":scale_ref} if scale_ref else {}
    if device_priority:
        opt["device_priority"]=device_priority
        if rejected_devices:
            assert not set(device_priority)&set(rejected_devices)
            opt["rejected_devices"]=list(rejected_devices)
        extra.extend(["timing_devices.py","test_timing_devices.py"])
    if idle_before_ns is not None:
        from cadence import IDLE_NS
        assert idle_before_ns==IDLE_NS
        opt.update(idle_before_ns=IDLE_NS,cadence_record="records/T-cadence.md")
        extra.extend(["records/T-cadence.md","test_cadence.py"])
    if health_policy is not None:
        assert health_policy=="paired-events-v1" and not rejected_devices
        opt["health_policy"]=health_policy
    if retry_parent:
        opt["retry_parent"]=retry_parent
    code=["cadence.py","timing_paths.py","timing_verify.py","health.py","online.py","timing_schedule.py","study.py","test_timing.py",
          "test_health.py","HEALTH.md","timing_abort.py","test_timing_abort.py"]
    setup(name,prior,arms,decision=decision,samples=["latency_warm",pool],stage="latency",workers=1,
          assets=assets,extra=[*code,*extra],pool=pool,warmup=10,passes=2,
          extensions=extensions or {},quality=quality or {},targets=targets or [],k=k,**opt)


def references():
    import reduced
    cfg=reduced.config()
    arms=reduced.arms(cross=True)
    cpu=path_for("D03","out/material.json")
    audit=[str(cpu.relative_to(R)),str((cpu.parent.parent/"receipt.json").relative_to(R))]
    decision="records/R03.md"
    base=dict(decision=decision,round_id="R03",extension="reduced",extra=["test_reduced.py","refs.py",
              "REDUCED.md","arm_checks.py","study.py"],assets=cfg["assets"]+["logs/reduced_cpu_01.log",*audit],
              support_plan=cfg,check_arms=True,cpu_parents=["D01","D03"])
    for name,prior,part in [("R03s","R01","smoke"),("R03v","R03s","regression")]:
        setup(name,list(dict.fromkeys([prior,"R01","R00a1"])),["ag",M,*arms],samples=[part],audit=True,
              workers=6 if part=="smoke" else 8,**base)
    setup("R03",["R01","R03v","R00a1"],arms[2:],cache=True,amount=3_000_000_000,**base)
    pairs=[];factorials={}
    for method in ("cover","random"):
        for n in (4,8,16):
            search,ref,sync=(f"ag_{method}_{t}" for t in (f"{n}_32",f"32_{n}",n))
            mer=f"merger_{method}_{n}"
            factorials[f"{method}_{n}"]=["ag",search,ref,sync]
            pairs.extend([(sync,"ag"),(sync,P),(sync,M),(sync,search),(sync,ref),
                         (search,"ag"),(ref,"ag"),(mer,M),(mer,P)])
            if method=="cover":
                pairs.extend([(sync,f"ag_random_{n}"),(mer,f"merger_random_{n}")])
    paired("S03",["R01","R03"],decision,pairs,factorials=factorials,amount=2_500_000_000)


def indexed():
    path=path_for("D01x","out/readouts.sqlite")
    idx=get(path_for("D01x","out/summary.json"))
    assert idx["sha256"]==sha(path) and R/idx["path"]==path
    assert idx["source_run"]==get(FROZEN/"R01.json")["run_id"]
    return dict(reuse_index=dict(tag="D01x",path=idx["path"],sha=idx["sha256"],source=idx["source_run"]),
                cpu_parents=["D01x"])


def extension_series(name,ext,decision,controls,arms,full_arms,code,assets,complete,amount):
    for suffix,samples in (("s","smoke"),("v","regression"),("","A")):
        if not suffix and not complete:
            break
        parents={"s":["R01"],"v":[name+"s","R01"],"":["R01",name+"v"]}[suffix]
        more={} if suffix else indexed()
        bound=assets.copy()
        if not suffix:
            bound.append(more["reuse_index"]["path"])
        setup(name+suffix,parents,[*controls,*arms] if suffix else full_arms,
              decision=decision,round_id=name,extension=ext,
              extra=[*code,"arm_checks.py","study.py","reuse.py"],assets=bound,
              samples=[samples] if suffix else None,audit=bool(suffix),cache=not suffix,check_arms=True,
              workers=6 if samples=="smoke" else 8,amount=500_000_000 if suffix else amount,**more)


def feedback(complete):
    import recursive
    d="records/R04.md"
    extension_series("R04","recursive",d,["ag"],recursive.arms(),recursive.arms(),
                     ["recursive.cpp","test_recursive.py","RECURSIVE.md"],
                     ["build/recursive_v1.so","logs/recursive_cpu_01.log"],complete,500_000_000)
    pairs=[("recur_j","recur_t")]
    pairs+=[(a,b) for a in ["recur_j","recur_t"] for b in ["ag","fg","A192",P,M,FULL]]
    paired("S04",["R01","R04"],d,pairs)


def surgery_series(complete):
    import surgery
    d="records/R05.md"
    new=[a for a in surgery.ARMS if surgery.SPECS[a][1]!="identity"]
    extension_series("R05","surgery",d,[P,M],surgery.ARMS,new,
                     ["tracks.py","test_tracks.py","test_surgery.py","SURGERY.md","TRACKS.md"],
                     ["logs/tracks_cpu_01.log"],complete,2_000_000_000)
    pairs=[(a,surgery.SPECS[a][0]) for a in new]
    pairs+=[(a,P) for a in new if surgery.SPECS[a][0]==M]
    fac={}
    for prefix,parent in [("sp_",P),("sm_",M)]:
        fac[prefix+"cuts"]=[parent,prefix+"coverage",prefix+"residual",prefix+"both"]
        fac[prefix+"residual_parts"]=[parent,prefix+"rd",prefix+"rc",prefix+"residual"]
        fac[prefix+"low_distance"]=[parent,prefix+"rd_fo",prefix+"rd_lr",prefix+"rd"]
        for x,y in [("residual","rd"),("residual","rc"),("both","coverage"),("both","residual")]:
            pairs.append((prefix+x,prefix+y))
    paired("S05",["R01","R05"],d,pairs,factorials=fac)


def resize_series(tag="T00c"):
    from timing_schedule import edge
    from verify_run import state_for
    root,_,st=state_for(tag)
    assert st["status"]=="verified" and sha(root/"summary.json")==get(root/"review.json")["details"]["time_summary"]
    scales=get(root/"summary.json")["scale"]
    names=sorted({v["chosen"] for v in scales.values()}-{FULL})
    if not names:
        print("No additional scale: Full already measured")
        return
    d="records/T00.md"
    for name,prior,part in (("V00s",None,"smoke"),("V00v","V00s","regression"),("V00","V00v",None)):
        setup(name,[tag]+([prior] if prior else []),names,decision=d,round_id="T00",stage="resize",
              extra=["timing_schedule.py","study.py"],assets=[str((root/"summary.json").relative_to(R))],
              k=0,samples=[part] if part else None,audit=part is not None,workers=6 if name=="V00s" else 8,
              scale_parent=tag,scale_targets=sorted(scales),scale_selection=scales,repeat_parent=prior,
              direct_sizes={a:edge(a) for a in names})
    pairs=[(a,b) for a in names for b in [FULL,P,M,"ag","A192"]]
    pairs.extend((a,b) for b in names for a in ("ag",M))
    paired("SV00",["R01","V00"],d,pairs)


if __name__=="__main__":
    import sys
    for item in sys.argv[1:]:
        if item=="T00":
            timer("T00",["R01"],[FULL,"resize532","resize616","ag",M],"records/T00.md",targets=["ag",M])
        elif item in ("R04sv","R04"):
            feedback(item=="R04")
        elif item in ("R05sv","R05"):
            surgery_series(item=="R05")
        elif item=="V00":
            resize_series()
        elif item=="R01s":
            shuffle()
        elif item=="R03":
            references()
        else:
            raise ValueError(item)

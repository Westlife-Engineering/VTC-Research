"""Prospective independent scale selection and full, co-measured input timings."""
import sys

from control import E,R,get,sha
from verify_run import state_for
from configure import setup,timer
from designs import paired,FULL,P,M,AP
from stage_b01 import scales
from timing_schedule import edge
from time_followup import measured
from timing_paths import R03,U09,R19,U20

DECISION="records/T02.md"
TARGETS=[U09[0],U20[0],"m15_p_lf_j",R03,"e17_p_no_mean",U09[1],U20[1],"c18_p_j",U09[2],U20[2]]
ANCHORS=[FULL,P,M,AP,"ag","fg","A192","mean","uniform"]
PATHS=["stage_timing.py","timing_paths.py","test_timing_paths.py","time_followup.py","test_stage_timing.py"]
EXTRAS={**{k:("U09","prefix_router") for k in U09},
        **{k:("R19","live_cuts") for k in R19},
        **{k:("U20","two_cell_router") for k in U20},
        R03:("R03","reduced")}
PROGS={k:ext for k,(_,ext) in EXTRAS.items()}


def direct(a):
    if a in ANCHORS:return "R01"
    if a in EXTRAS:return EXTRAS[a][0]
    assert a.startswith("resize") and edge(a)<672
    return "V00" if a=="resize616" else "V02"


def sources(arms):
    refs={k:direct(k) for k in arms}
    assert len(refs)==len(arms)
    return refs,list(dict.fromkeys(refs.values()))


def devices(tag):
    _,cfg,_,_=measured(tag)
    return dict(device_priority=cfg["device_priority"],rejected_devices=cfg.get("rejected_devices",[]))


def ready(quality):
    for name in set(quality.values()):
        _,job,state=state_for(name)
        assert state["status"]=="verified"
        cfg=job["config"]
        assert cfg["samples"]==["A","calibration"] and not cfg["audit"]
        assert set(k for k,v in quality.items() if v==name)<=set(cfg["arms"])
    assert "from timing_paths import match_path" in (E/"timing_verify.py").read_text()


def t02(last,*,schedule=timer,name="T02",doc=DECISION,opts=None):
    quality,tags=sources([FULL,*TARGETS])
    ready(quality)
    arms=[FULL,"resize532","resize616",*TARGETS]
    params=devices(last) if opts is None else opts
    schedule(name,[*tags,last],arms,doc,targets=TARGETS,quality=quality,
             extensions=PROGS,extra=PATHS,assets=["logs/paths-clock-01.log"],**params)


def missing(tag):
    selected=scales(tag)
    assert set(selected)==set(TARGETS)
    scales_used=sorted({v["chosen"] for v in selected.values()}-{FULL})
    known=state_for("V00")
    assert known[2]["status"]=="verified" and known[1]["config"]["arms"]==["resize616"]
    remaining=[k for k in scales_used if k not in known[1]["config"]["arms"]]
    if not remaining:
        print("All required quality references have been verified.")
        return
    assert remaining==["resize532"]
    root=state_for(tag)[0]
    for name,prior,part in (("V02s",None,"smoke"),("V02v","V02s","regression"),("V02","V02v",None)):
        setup(name,[tag]+([prior] if prior else []),remaining,decision=DECISION,round_id="T02",stage="resize",
              extra=["timing_schedule.py","study.py","stage_timing.py"],assets=[str((root/"summary.json").relative_to(R))],
              k=0,samples=[part] if part else None,audit=part is not None,workers=6 if name=="V02s" else 8,
              scale_parent=tag,scale_targets=sorted(selected),scale_selection=selected,repeat_parent=prior,
              direct_sizes={a:edge(a) for a in remaining})
    paired("SV02",["R01","V02"],DECISION,[(a,b) for a in remaining for b in [FULL,P,M,"ag","A192"]])


def structure(selected):
    assert set(selected)==set(TARGETS)==set(EXTRAS)
    resize=sorted({v["chosen"] for v in selected.values()}-{FULL})
    arms=[k for pair in zip(TARGETS,ANCHORS) for k in pair]+[TARGETS[-1],*resize]
    assert len(arms)==len(set(arms))==19+len(resize)
    pairs=[(a,b) for a in arms for b in (FULL,P,M) if a!=b]
    pairs.extend((a,b) for a in TARGETS for b in (*ANCHORS,*resize) if a!=b)
    base,split,early=U09
    no_mean,high,both=R19
    prefix,device,host=U20
    pairs.extend([(early,split),(split,base),(early,base),(no_mean,base),(high,base),
                  (both,base),(both,no_mean),(both,high),(host,device),(early,prefix)])
    pairs.extend((a,no_mean) for a in U20)
    pairs.extend((a,prefix) for a in (device,host))
    pairs.extend((a,b) for a in U20 for b in (base,both))
    return arms,list(dict.fromkeys(pairs)),{"mean_action":[base,no_mean,high,both]}


def t03(tag,*,schedule=timer,name="T03",doc=DECISION,opts=None):
    selected=scales(tag)
    arms,pairs,facts=structure(selected)
    quality,tags=sources(arms)
    ready(quality)
    params=devices(tag) if opts is None else opts
    schedule(name,[*tags,tag],arms,doc,pool="latency_A",quality=quality,extensions=PROGS,
             scales={a:tag for a in selected},extra=PATHS,assets=["logs/paths-clock-01.log"],**params)
    paired("S"+name,tags,doc,pairs,facts,arms=arms,timing=(name,arms),amount=3_000_000_000)


if __name__=="__main__":
    {"T02":t02,"V02":missing,"T03":t03}[sys.argv[1]](sys.argv[2])

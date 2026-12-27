"""CPU schema guard against complete quality witnesses. No latency measurement."""
from collections import Counter
from pathlib import Path
import sys
from control import E,get,put
from stage_timing import TARGETS,direct,PROGS
from timing_paths import R03,MERGER,match_path
from timing_verify import match
from configure import timed_sources
from study import info
from runio import rows
from verify_run import readlines


def walk(row):
    # Model the absence of quality-only metadata. Verify the checker on both pass types.
    extra={"readout_arm","route_reused","order","sparse","gram_sha","prefix_maps_sha","merger_sha",
           "maps_sha","hit","defect","coverage","second"}
    new={k:v for k,v in row.items() if k not in extra}
    if row["arm"]==R03:
        new.update(search_reused=False,bank_bytes=8*MERGER)
    match(new,row)
    match_path(new,row)
    match_path(new,new,repeat=True)


def main(path):
    state=get(path);cfg=state["config"]
    tag_map=cfg["quality"]
    assert set(tag_map)==set(TARGETS) and set(cfg["parents"])==set(tag_map.values())
    assert cfg["samples"] in (["regression"],["A","calibration"])
    suffix="v" if cfg["samples"]==["regression"] else ""
    assert all(direct(a)+suffix==tag for a,tag in tag_map.items())
    keys={s["id"] for s in rows(cfg["samples"])}
    sources,assets,_=timed_sources(cfg["parents"],tag_map,PROGS,(),(),None)
    actual=set()
    for tag in cfg["parents"]:
        _,job,receipt,files=info(tag)
        assert job["samples"]==state["samples"] and receipt["receipt"]==state["receipts"][tag]
        for f in files:
            for row in readlines(f):
                a=row["arm"]
                if tag_map.get(a)!=tag:continue
                i=row["id"]
                assert i in keys and (i,a) not in actual
                walk(row)
                actual.add((i,a))
    assert len(actual)==len(keys)*len(tag_map)
    out=path.parent/"out";out.mkdir()
    put(out/"summary.json",dict(images=len(keys),counts=Counter(a for _,a in actual),
                                 dependencies=sources,assets=assets,simulated_schema_only=True))
    print(len(actual),"verified quality schemas")


def config(full):
    from designs import write
    suffix="" if full else "v"
    table={a:direct(a)+suffix for a in TARGETS}
    name="H02"+suffix
    code=["stage_timing.py","timing_paths.py","timing_verify.py","test_timing_paths.py","configure.py","designs.py",
          "stage_b01.py","test_stage_timing.py","time_followup.py","paired.py","tables.py","health.py","timing_schedule.py"]
    tags=list(dict.fromkeys(table.values()))
    write(name,dict(name=name,kind="analysis",program="timing_preflight.py",code=code,decision="records/T02.md",
          parents=tags,pred=tags,quality=table,samples=["A","calibration"] if full else ["regression"],
          outputs=["summary.json"],reserve_bytes=10_000_000))


if __name__=="__main__":
    if sys.argv[1]=="config":
        config(False);config(True)
    else:
        main(Path(sys.argv[1]))

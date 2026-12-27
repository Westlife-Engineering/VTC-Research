"""D133. Same paired image interventions, without any directly hit or control rows."""
from pathlib import Path
import csv
import math
import sys

from control import digest, get, lock, put
from designs import write
import deletion_stats as ds
import propagation_effects as pe
import study as st


def config(name="D133",job="R114",source="D114j"):
    base=pe.config(source,"D110i",job)
    return dict(base,name=name,source=source,program="deletion_study.py",decision="records/D133.md",
        parents=[*base["parents"],source],code=base["code"]+[
            "propagation_effects.py","deletion_stats.py","test_deletion_stats.py","test_deletion_study.py",
            "records/R114.md","DELETION_STATS.md"],
        outputs=["summary.json",*(k+".csv" for k in ds.TABLES)])


def check_parents(state):
    cfg=state["config"]
    job,source=cfg["job"],cfg["source"]
    assert cfg==config(state["name"],job,source)
    for j,name in enumerate(cfg["parents"]):
        root,f,record,_=st.info(name)
        assert root.name==state["parents"][j] and record["receipt"]==state["receipts"][name]
        if name==job:
            assert f["config"]["level"]=="complete" and f["config"]["stage"]=="propagation"
            assert f["code"]["records/D133.md"]==state["code"]["records/D133.md"]
            assert f["code"]["propagation_verify.py"]==state["code"]["propagation_verify.py"]
        if name==source:
            assert f["config"]==pe.config(source,"D110i",job)
            assert state["parents"][:-1]==f["parents"] and state["samples"]==f["samples"]
            assert {k:v for k,v in state["receipts"].items() if k!=name}==f["receipts"]
            for k in ("paired.py","swap_effects.py","propagation_stats.py","propagation_effects.py","carrier_source.py"):
                assert f["code"][k]==state["code"][k]


def reconcile(results,original):
    def common(rows):
        subset=[x for x in rows if x["component"]=="common"]
        indexed={(r["dataset"],int(r["donor"]),r["arm"]):r for r in subset}
        assert len(indexed)==len(subset)
        return indexed
    source=common(original)
    out=common(results)
    assert set(source)==set(out)
    matched=0
    for k,z in out.items():
        r=source[k]
        for field in ("n","ok","insufficient_controls","reps"):
            assert int(r[field])==z[field]
        assert z["used"]+z["empty"]==z["ok"]
        # Empty complements have zero incremental effect for the common view.
        for field in ("score_sum","alarm_net"):
            assert math.isclose(float(r[field]),z[field],rel_tol=1e-11,abs_tol=1e-10)
        if z["empty"]:
            continue
        single = [side+"_"+name+edge for side in ("treated","control")
                  for name in ("shift","alarm_shift_pp") for edge in ("","_lo","_hi")]
        for field in ("score","score_lo","score_hi","alarm_pp","alarm_lo","alarm_hi","valid",*single):
            if z[field] is None:
                assert r[field]==""
            else:
                assert math.isclose(float(r[field]),z[field],rel_tol=1e-11,abs_tol=1e-10),(k,field)
        matched+=1
    return dict(common_sums=len(out),common_intervals=matched,
                empty_layouts=sum(r["empty"] for r in out.values()))


def main(path):
    state=get(path)
    check_parents(state)
    cfg=state["config"]
    data=pe.load(cfg)
    assert len(data)==12221 and sum(bool(x["swaps"]) for x in data)==566
    st.check_stop()
    tables=ds.analyze(data,seed=cfg["seed"],reps=cfg["resamples"])
    assert set(tables)==set(ds.TABLES)
    with st.path_for(cfg["source"],"out/effects.csv").open() as f:
        cross=reconcile(tables["effects"],csv.DictReader(f))
    assert cross["common_sums"]==12
    with st.path_for(cfg["source"],"out/groups.csv").open() as f:
        lines = [r for r in csv.DictReader(f) if r["component"]=="common" and r["group"]=="all"]
    original = {(r["dataset"],int(r["donor"]),r["arm"]):r for r in lines}
    assert len(original)==len(lines)==12
    for r in tables["groups"]:
        if r["component"]=="common" and r["group"]=="all":
            old = original.pop((r["dataset"],r["donor"],r["arm"]))
            # An empty complement leaves common identical to the original, with no transitions.
            for k in ("control_gain","control_loss","treated_gain","treated_loss"):
                assert r[k]==int(old[k])
    assert not original
    cross["common_transitions"]=4*len(lines)
    st.check_stop()
    out=path.parent/"out"
    out.mkdir()
    for name,rows in tables.items():
        assert rows
        pe.tables_to_csv(out/(name+".csv"),rows)
    put(out/"summary.json",dict(job=cfg["job"],source=cfg["source"],cross=cross,
        samples=state["samples"],receipts=state["receipts"],seed=42,resamples=2000,
        tables={k:len(v) for k,v in tables.items()},id_hash=digest([r["id"] for r in data])),new=True)


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        write("D133",config())
    elif sys.argv[1]=="export":
        from reference_tables import Export
        from review_tables import subset
        with lock("timing",shared=True):
            tag=sys.argv[2]
            ex=Export(tag)
            ex.source(tag,"summary.json")
            for key in ds.TABLES:
                subset(ex,tag,key)
            ex.end()
    else:
        main(Path(sys.argv[1]))

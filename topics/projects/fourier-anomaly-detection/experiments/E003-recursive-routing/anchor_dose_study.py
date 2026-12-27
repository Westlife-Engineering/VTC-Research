"""D142j. Match both donor identities and the Q controls before publishing any contrasts."""
import csv
import math
from pathlib import Path
import sys

import anchor_mix_study as baseline
import anchor_mix_stats as prior
import anchor_dose_stats as stats
from anchor_dose_verify import KEYS
from control import digest, get, lock, put
import propagation_effects as pe
from stage_anchor_dose import ARM, DOC, FRESH, STAGE
import study as st
from verify_run import readlines


def config(name="D142j",dose="R142"):
    base=baseline.config()
    return dict(base,name=name,dose=dose,program="anchor_dose_study.py",decision=DOC,
                parents=base["parents"]+["D137j",dose],pred=base["pred"]+[dose],
                code=base["code"]+["anchor_mix_study.py","records/R137.md",*FRESH],
                reserve_bytes=200_000_000,outputs=["summary.json",*(k+".csv" for k in stats.TABLES)])


def parents(state):
    cfg=state["config"]
    assert cfg==config(state["name"],cfg["dose"])
    for j,tag in enumerate(cfg["parents"]):
        root,source,r,_=st.info(tag)
        assert state["parents"][j]==root.name and state["receipts"][tag]==r["receipt"]
        if tag=="D137j":
            assert source["config"]==baseline.config()
            assert state["parents"][:-2]==source["parents"] and source["samples"]==state["samples"]
            assert all(state["receipts"][k]==v for k,v in source["receipts"].items())
            for k in [*source["config"]["code"],"anchor_mix_study.py","records/R137.md"]:
                assert state["code"][k]==source["code"][k]
        if tag==cfg["dose"]:
            assert source["config"]["level"]=="complete" and source["config"]["stage"]==STAGE
            assert all(state["code"][k]==source["code"][k] for k in FRESH)


def add(data,events):
    need={r["id"]:r for r in data if r["swaps"]}
    assert len(need)==sum(bool(r["swaps"]) for r in data)
    counts=dict(images=len(need),replayed=0,crossed=0,skipped=0)
    for row in events:
        a=need.pop(row["id"])
        assert row["arm"]==ARM and row["role"]==a["role"]=="A" and a["tiny"]
        assert row["base"]["score"]==a["base"]["R"] and row["branch"]==a["branch"]
        assert len(row["swaps"])==len(a["swaps"])==2
        counts["replayed"]+=1
        for j,(d,s) in enumerate(zip(row["swaps"],a["swaps"],strict=True)):
            assert d["donor"]==s["donor"]==j and d["status"]==s["status"]
            if d["status"]!="ok":
                assert d["status"]=="insufficient_controls" and s["mix"] is None and "scores" not in d
                s["dose"]=None
                counts["skipped"]+=1
                continue
            assert d["normal"]==1-j and set(d["scores"])==set(KEYS)
            base=prior._grid(a,s)[0]
            for k,r in d["scores"].items():
                assert r["score"]==r["yes"]-r["no"] and r["position_hash"]==row["base"]["position_hash"]
                if k[0]=="Q":
                    assert r["score"]==base["QCT".index(k[1])]
            s["dose"]={k:r["score"] for k,r in d["scores"].items() if k[0]!="Q"}
            s["dose_energy"]=d["energy"]
            counts["replayed"]+=2
            counts["crossed"]+=len(s["dose"])
    assert not need
    return counts


def compare(table,name):
    # Use the original source CSV, never a rounded display value.
    def key(r):
        return tuple(str(r.get(k,"")) for k in ("dataset","donor","arm","group","omitted"))
    current=[r for r in table if r["component"]=="Q" and r["group"] in prior.GROUPS]
    lookup={key(r):r for r in current}
    assert len(current)==len(lookup)>0
    with st.path_for("D137j","out/"+name+".csv").open() as f:
        for old in csv.DictReader(f):
            if old["component"]!="Q":
                continue
            r=lookup.pop(key(old))
            assert set(old)==set(r)
            for k,v in old.items():
                x=r[k]
                if v!=("" if x is None else str(x)):
                    assert math.isclose(float(v),float(x),rel_tol=1e-12,abs_tol=1e-10),(k,x,v)
    assert not lookup
    return len(current)


def stream(tag):
    for f in st.select_paths([tag]):
        st.check_stop()
        yield from readlines(f)


def main(path):
    state=get(path)
    parents(state)
    cfg=state["config"]
    data=pe.load(cfg)
    mixed=baseline.join(data,stream(cfg["mix"]))
    assert mixed==dict(images=566,replays=5650,crossed=4520,skipped=2)
    proof=add(data,stream(cfg["dose"]))
    assert proof==dict(images=566,replayed=2826,crossed=13560,skipped=2)
    tables=stats.analyze(data,seed=cfg["seed"],reps=cfg["resamples"],stop=st.check_stop)
    assert set(tables)==set(stats.TABLES)
    old={k:compare(tables[k],k) for k in prior.TABLES}
    cross=baseline.crosscheck(tables)
    out=path.parent/"out"
    out.mkdir()
    for name,table in tables.items():
        assert table
        pe.tables_to_csv(out/(name+".csv"),table)
    put(out/"summary.json",dict(job=cfg["dose"],mix=cfg["mix"],rows=len(data),cross=cross,original=old,
        samples=state["samples"],source=state["receipts"],seed=cfg["seed"],resamples=cfg["resamples"],
        tables={k:len(v) for k,v in tables.items()},proof=proof,id_hash=digest([r["id"] for r in data])),new=True)


def export(tag):
    from reference_tables import Export
    from review_tables import subset
    ex=Export(tag)
    ex.source(tag,"summary.json")
    for name in stats.TABLES:
        subset(ex,tag,name)
    ex.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        with lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(Path(sys.argv[1]))

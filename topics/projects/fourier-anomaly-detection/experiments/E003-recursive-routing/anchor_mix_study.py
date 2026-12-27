"""D137j. Equal length and coordinates; cross anchored and remaining R visual rows."""
import csv
from pathlib import Path
import sys

import anchor_mix_stats as ms
from anchor_mix_verify import ARM, MIX, KEYS, REPLAY
from control import digest, get, lock, put
from deletion_study import reconcile
import propagation_effects as pe
import study as st
from verify_run import readlines


def config(name="D137j", mix="R137"):
    base = pe.config("D114j","D110i","R114")
    return dict(base,name=name,mix=mix,program="anchor_mix_study.py",decision="records/R137.md",
        parents=[*base["parents"],"D114j","D133",mix],pred=[*base["pred"],mix],
        code=base["code"]+["propagation_effects.py","deletion_stats.py","deletion_study.py",
                            "records/D133.md","records/R114.md","anchor_mix_verify.py","anchor_mix_worker.py",
                            "anchor_mix_stats.py","test_anchor_mix_stats.py","test_anchor_mix.py",
                            "ANCHOR_MIX_STATS.md","stage_anchor_mix.py"],
        reserve_bytes=150_000_000, outputs=["summary.json",*(k+".csv" for k in ms.TABLES)])


def check_parents(state):
    cfg = state["config"]
    assert cfg == config(state["name"],cfg["mix"])
    for j, name in enumerate(cfg["parents"]):
        root, f, record, _ = st.info(name)
        assert root.name == state["parents"][j] and record["receipt"] == state["receipts"][name]
        if name == cfg["mix"]:
            assert f["config"]["level"] == "complete" and f["config"]["stage"] == "anchor_mix"
            for k in ("records/R137.md","anchor_mix_verify.py","anchor_mix_worker.py","records/D133.md"):
                assert state["code"][k] == f["code"][k]
        elif name == "D114j":
            assert f["config"] == pe.config("D114j","D110i","R114")
            assert state["parents"][:-3] == f["parents"] and state["samples"] == f["samples"]
            assert all(state["receipts"][k] == v for k, v in f["receipts"].items())
            for k in ("paired.py","swap_effects.py","propagation_stats.py","propagation_effects.py","carrier_source.py"):
                assert f["code"][k] == state["code"][k]
        elif name == "D133":
            for k in ("deletion_stats.py","deletion_study.py","records/D133.md"):
                assert f["code"][k] == state["code"][k]


def join(rows, mixes):
    need = {r["id"]:r for r in rows if r["swaps"]}
    assert len(need) == sum(bool(r["swaps"]) for r in rows)
    counts = dict(images=len(need),replays=0,crossed=0,skipped=0)
    for record in mixes:
        old = need.pop(record["id"])
        assert old["role"] == record["role"] == "A" and old["tiny"] and record["arm"] == ARM
        assert record["base"]["score"] == old["base"]["R"]
        assert record["branch"] == old["branch"]
        assert len(record["swaps"]) == len(old["swaps"]) == 2
        for s,new in zip(old["swaps"],record["swaps"],strict=True):
            assert new["status"] == s["status"] and new["donor"] == s["donor"]
            if s["status"] != "ok":
                assert new["status"] == "insufficient_controls" and "scores" not in new
                s["mix"] = None
                counts["skipped"] += 1
                continue
            assert set(new["scores"]) == set(KEYS)
            values = {k:v["score"] for k,v in new["scores"].items()}
            assert all(v["score"] == v["yes"]-v["no"] and v["position_hash"] == record["base"]["position_hash"]
                       for v in new["scores"].values())
            t,c = (s[k+"_scores"]["R"] for k in ("treated","control"))
            assert tuple(values[k] for k in REPLAY) == (old["base"]["R"],t["common"],c["common"],t["local"],c["local"])
            s["mix"] = {**{k:values[k] for k in MIX}, **new["energy"]}
            counts["replays"] += 5
            counts["crossed"] += 4
    assert not need
    return counts


def crosscheck(t):
    current = [dict(r,component="common",empty=0) for r in t["effects"]
               if r["component"] == "Q" and r["group"] == "all"]
    with st.path_for("D114j","out/effects.csv").open() as f:
        cross = reconcile(current,[z for z in csv.DictReader(f) if z["arm"]=="R"])
    assert cross["common_intervals"] == cross["common_sums"] == 4
    for r in t["effects"]:
        assert r["arm"] == "R" and r["used"] == {
            ("VisA","hit"):487, ("MVTec","hit"):59, ("VisA","all"):505, ("MVTec","all"):60
        }[r["dataset"],r["group"]]
    return cross


def main(path):
    state = get(path)
    check_parents(state)
    cfg = state["config"]
    data = pe.load(cfg)
    def incoming():
        for f in st.select_paths([cfg["mix"]]):
            st.check_stop()
            yield from readlines(f)
    proof = join(data, incoming())
    assert proof == dict(images=566,replays=5650,crossed=4520,skipped=2)
    tables = ms.analyze(data,seed=cfg["seed"],reps=cfg["resamples"],stop=st.check_stop)
    assert set(tables) == set(ms.TABLES)
    cross = crosscheck(tables)
    out = path.parent/"out"
    out.mkdir()
    for name, entries in tables.items():
        assert entries
        pe.tables_to_csv(out/(name+".csv"),entries)
    put(out/"summary.json",dict(job=cfg["job"],mix=cfg["mix"],rows=len(data),cross=cross,
            samples=state["samples"],source=state["receipts"],seed=42,resamples=2000,proof=proof,
            tables={k:len(v) for k,v in tables.items()},id_hash=digest([r["id"] for r in data])),new=True)


def export(tag):
    from reference_tables import Export
    from review_tables import subset
    ex = Export(tag)
    ex.source(tag,"summary.json")
    for name in ms.TABLES:
        subset(ex,tag,name)
    ex.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        with lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(Path(sys.argv[1]))

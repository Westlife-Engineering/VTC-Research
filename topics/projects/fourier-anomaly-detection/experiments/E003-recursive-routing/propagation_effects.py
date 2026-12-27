"""D114j. Test propagation in held-fixed A layouts. Never expose these rows to a selector."""
from pathlib import Path
import sys

from carrier_source import NAMES, thresholds, originals, tables_to_csv
from control import get, put, digest
from runio import rows, product
from study import check_stop, path_for, select_paths
from verify_run import readlines
from propagation_stats import analyze, TABLES, PARTS, ARMS


def config(name,index,job):
    pred=["R01","R69",job]
    return dict(name=name,kind="analysis",program="propagation_effects.py",decision="records/R114.md",
        parents=[*pred,index,"S01","S66"],pred=pred,samples=["A","calibration"],seed=42,resamples=2000,
        job=job,index=index,code=["propagation_stats.py","propagation_verify.py","propagation_input.py",
             "stage_propagation.py","test_propagation_stats.py","test_propagation_verify.py","test_propagation_input.py",
             "carrier_source.py","carrier_verify.py","swap_matched.py","swap_effects.py","paired.py",
             "STATS.md","PROPAGATION_INPUT.md","PROPAGATION_STATS.md","mosaic_verify.py"],
        reserve_bytes=200_000_000,outputs=["summary.json",*(k+".csv" for k in TABLES)])


def flatten(s,r,history):
    assert all(s[k]==r[k] for k in ("id","sha256","role")) and r["role"]=="A"
    assert r["branch"]==history[NAMES["R"]]["branch"]
    for a,t in NAMES.items():
        assert all(r["base"][a][k]==history[t][k] for k in ("score","yes","no","position_hash"))
    assert len(r["swaps"])==2*int(s["tiny"])
    swaps=[]
    for w in r["swaps"]:
        row={k:w[k] for k in ("donor","status","treated_sq","control_sq","mismatch_sq","max_gap")}
        target=set(s["target"][0])
        assert w["treated"]==sorted(target)
        row["hits"]={a:len(set(history[t]["selected"])&target) if a!="F" else len(target)
                     for a,t in NAMES.items()}
        for side in ("treated_scores","control_scores"):
            row[side]={a:{k:v["score"] for k,v in z.items()} for a,z in (w[side] or {}).items()}
        if "drop" in w:
            row["drop"]=drop_scores(w["drop"],row["hits"],row["status"])
        swaps.append(row)
    return swaps


def drop_scores(views,hits,status):
    if status!="ok":
        assert status=="insufficient_controls" and views is None
        return None
    assert set(views)==set(ARMS)
    result={}
    for a,z in views.items():
        k=(576 if a=="F" else 192)-2*hits[a]
        assert z["k"]==k and k>=0 and set(z)=={"k","base","treated","control"}
        out=result[a]=dict(k=k)
        for side in ("base","treated","control"):
            v=z[side]
            assert (v is None)==(k==0)
            if v is not None:
                assert v["score"]==v["yes"]-v["no"] and v["position_hash"]==z["base"]["position_hash"]
            out[side]=v["score"] if k else None
    return result


def load(cfg):
    data=rows(["A","calibration"])
    assert len(data)==12221
    raw=originals(data)
    samples={s["id"]:s for s in data}
    extra={}
    for p in select_paths([cfg["job"]]):
        check_stop()
        for r in readlines(p):
            sid=r["id"]
            assert sid not in extra and r["arm"]=="offline_114"
            extra[sid]=flatten(samples[sid],r,raw[sid])
    assert len(extra)==2381
    result=[]
    for s in data:
        sid=s["id"]
        obs=raw.pop(sid)
        v={k:s[k] for k in ("id","dataset","product","role","label","tiny","group_id")}
        v.update(branch=obs[NAMES["R"]]["branch"],base={k:obs[a]["score"] for k,a in NAMES.items()},
                 swaps=extra.pop(sid) if s["role"]=="A" else [])
        result.append(v)
    assert not raw and not extra
    return result


def verify(t,index):
    cuts,points=thresholds()
    for row in t["actual"]:
        a=NAMES[row["arm"]]
        if row["product"]=="*":
            q=points[row["dataset"],a]
            for k,m in (("fp","fpr"),("tp","recall"),("tiny_tp","tiny_recall")):
                assert q[m]==row[k]
        else:
            assert cuts[product(row),a]==row["cut"]
    assert len(t["actual"])==87
    fixed={r["dataset"]:r for r in get(path_for(index,"out/summary.json"))["totals"] if r["size"]=="tiny"}
    assert set(fixed)=={"VisA","MVTec"}
    expected={(ds,j,a,mode,key) for ds in fixed for j in (0,1) for a in ARMS
              for mode in PARTS for key in ("R_only","M_only")}
    matched=len(expected)
    for row in t["groups"]:
        key=row["group"]
        if key in ("R_only","M_only"):
            assert row["n"]==fixed[row["dataset"]][key]
            expected.remove((row["dataset"],row["donor"],row["arm"],row["component"],key))
    assert not expected and matched==96
    return dict(thresholds=len(cuts),endpoints=3*len(points),original_exclusive_checks=matched)


def main(path):
    state=get(path)
    cfg=state["config"]
    assert cfg==config(state["name"],cfg["index"],cfg["job"])
    data=load(cfg)
    check_stop()
    t=analyze(data,seed=cfg["seed"],reps=cfg["resamples"])
    assert set(t)==set(TABLES)
    cross=verify(t,cfg["index"])
    out=path.parent/"out"
    out.mkdir()
    for name,entries in t.items():
        assert entries
        tables_to_csv(out/(name+".csv"),entries)
    put(out/"summary.json",dict(job=cfg["job"],index=cfg["index"],rows=len(data),cross=cross,
            samples=state["samples"],source=state["receipts"],seed=42,resamples=2000,
            tables={k:len(v) for k,v in t.items()},id_hash=digest([r["id"] for r in data])),new=True)


def export(tag):
    from reference_tables import Export
    from review_tables import subset
    ex=Export(tag)
    ex.source(tag,"summary.json")
    for name in TABLES:
        subset(ex,tag,name)
    ex.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        from control import lock
        with lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(Path(sys.argv[1]))

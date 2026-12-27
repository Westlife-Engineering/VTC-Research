"""D115j. Cross-check all matched-layout alarms against the frozen S115 quality study."""
from collections import Counter
from pathlib import Path
import math
import sys

from carrier_source import stream, tables_to_csv
from control import get, put, digest
from runio import rows
from study import check_stop, path_for
import angular_stats as stats


METRIC={"anomaly":"recall","tiny":"tiny_recall","normal":"fpr"}


def config(name,score,job):
    pred=["R01",job]
    return dict(name=name,kind="analysis",program="angular_effects.py",decision="records/R115.md",
        parents=[*pred,score],pred=pred,samples=["A","calibration"],seed=42,resamples=2000,
        job=job,score=score,code=["angular_stats.py","test_angular_stats.py","angular_verify.py",
            "angular_rows.py","stage_angular.py","test_angular_verify.py","carrier_source.py",
            "carrier_verify.py","swap_effects.py","paired.py","STATS.md","ANGULAR_STATS.md",
            "ANGULAR_ROWS.md","mosaic_verify.py","test_carrier.py","angular_worker.py"],
        reserve_bytes=300_000_000,outputs=["summary.json",*(k+".csv" for k in stats.TABLES)])


def load(cfg):
    data=rows(cfg["samples"])
    samples={s["id"]:s for s in data}
    assert len(data)==len(samples)==12221
    assert Counter(s["role"] for s in data)=={"calibration":9840,"A":2381}
    join={k:{} for k in samples}
    for tag,arms in [("R01",stats.LAYOUTS.values()),(cfg["job"],stats.ARMS)]:
        for r in stream(tag,arms):
            sid,arm=r["id"],r["arm"]
            assert arm in arms and arm not in join[sid]
            assert all(r[k]==samples[sid][k] for k in ("id","sha256","role"))
            assert math.isfinite(r["score"]) and r["score"]==r["yes"]-r["no"]
            assert len(set(r["selected"]))==len(r["selected"])==192
            join[sid][arm]=r["score"]
    fields=("id","dataset","product","role","label","tiny","group_id")
    assert all(scores.keys()==set(stats.ALL) for scores in join.values())
    return [dict({k:r[k] for k in fields},scores=join[r["id"]]) for r in data]


def cross(t,summary,details):
    assert summary["split"]=="A" and summary["resamples"]==2000 and summary["seed"]==42
    pairs={(r["dataset"],r["candidate"],r["reference"]):r for r in summary["pairs"]}
    quality={(r["dataset"],r["arm"]):r for r in summary["quality"]}
    domains={d for d,a in quality}
    assert len(quality)==len(summary["quality"]) and len(pairs)==len(summary["pairs"])
    base={(d,a,b,k) for d in domains for a,b in stats.PAIRS for k in stats.KINDS}
    expected={(q["dataset"],q["product"],a):q["thresholds"][a]["point"]
              for q in details["products"] for a in stats.ALL}
    assert len(expected)==len(details["products"])*len(stats.ALL)
    for r in t["cuts"]:
        assert expected.pop((r["dataset"],r["product"],r["arm"]))==r["cut"]
        assert r["cal_ties"]>0 and 0<=r["cal_fp"]<=r["cal_n"]//20
    assert not expected
    verified=0
    for row in t["alarms"]:
        d,a,b,k=(row[n] for n in ("dataset","candidate","reference","kind"))
        base.remove((d,a,b,k))
        if k=="other":
            continue
        m=METRIC[k]
        q=pairs[d,a,b]
        assert {n:row[n] for n in ("rescued","lost","n")}==q["transitions"][m]
        assert {n:row[n] for n in ("point","lo","hi","valid")}==q[m]
        assert dict(point=row["fixed"],lo=row["fixed_lo"],hi=row["fixed_hi"],
                    valid=row["valid"])==q["fixed_threshold"][m]
        for prefix,arm in [("own",a),("ref",b)]:
            z=quality[d,arm]
            assert z["denominator"][m]==row["n"] and z["numerator"][m]==row[prefix+"_hits"]
            assert (z[m]["point"],z[m]["lo"],z[m]["hi"])==tuple(row[prefix+"_"+v] for v in ("pp","lo","hi"))
        verified+=1
    assert not base
    omitted=Counter((r["dataset"],r["candidate"],r["reference"],r["kind"]) for r in t["leave_one"])
    raw={(d,a,b,k) for d in domains for a,b in stats.PAIRS for k in METRIC if k!="normal"}
    raw.update((d,a,b,"other") for d in domains for a,b in stats.PAIRS)
    for r in t["raw"]:
        key=tuple(r[k] for k in ("dataset","candidate","reference","kind"))
        raw.remove(key)
        assert omitted.pop(key,0)==r["common"]<=r["products"]
        if r["common"]:
            assert math.isclose(r["defect_change"]-r["normal_change"],r["point"],abs_tol=1e-10)
    assert not raw and not omitted
    return dict(thresholds=len(t["cuts"]),paired_endpoints=verified,raw=len(t["raw"]))


def main(path):
    state=get(path)
    cfg=state["config"]
    assert cfg==config(state["name"],cfg["score"],cfg["job"])
    data=load(cfg)
    check_stop()
    t=stats.analyze(data,seed=cfg["seed"],reps=cfg["resamples"])
    assert set(t)==set(stats.TABLES)
    check_stop()
    score=cfg["score"]
    checked=cross(t,get(path_for(score,"out/summary.json")),get(path_for(score,"out/details.json")))
    assert checked==dict(thresholds=270,paired_endpoints=84,raw=84)
    out=path.parent/"out"
    out.mkdir()
    for key,table in t.items():
        assert table
        tables_to_csv(out/(key+".csv"),table)
    put(out/"summary.json",dict(job=cfg["job"],score=score,rows=len(data),cross=checked,
        samples=state["samples"],source=state["receipts"],seed=42,resamples=2000,
        tables={k:len(v) for k,v in t.items()},id_hash=digest([r["id"] for r in data])),new=True)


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
        from control import lock
        with lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(Path(sys.argv[1]))

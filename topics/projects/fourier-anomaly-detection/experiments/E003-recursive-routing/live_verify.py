"""Cross-verify R19 after all GPU workers exit. A mismatch invalidates the wave."""
from collections import Counter, defaultdict
from arm_checks import same, VISUAL, EVIDENCE
from verify_run import readlines
from control import R, get, put, sha
from runio import rows, product
from study import info
from live_cuts import ARMS, SPECS, NO_MEAN, ORIGINAL, JOINT

SOURCE = {"G06":[ORIGINAL,"b6_m_bin"],"R12":[JOINT],
          "G15":[ARMS[1]],"G17":[ARMS[0]],"G18":[ARMS[2]]}
ROW = (*VISUAL,*EVIDENCE,"n","text_rows","x","action","branch","steps","signals")
BYTES = 2*(576*3584+3*2304*1280)


def anchors(dataset, f):
    target = {sid:{} for sid in dataset}
    for tag,arms in SOURCE.items():
        root, cfg, status, files = info(tag)
        assert root.name in f["parent_run_ids"]
        if tag!="R12":
            assert f["cpu"][tag]["receipt"]==status["receipt"]
        for path in files:
            for row in readlines(path):
                sid,arm = row["id"],row["arm"]
                if arm in arms and sid in target:
                    assert arm not in target[sid]
                    target[sid][arm]=row
        assert all(set(arms)<=group.keys() for group in target.values())
    return target


def one(row, control, n):
    name=row["arm"]
    gate,high=SPECS[name]
    base=control[name]
    same(row,base,ROW)
    if name!=NO_MEAN:
        assert gate==base["gate_arm"]
    assert row["gate_arm"]==gate
    same(row,control[gate],["signals","branch"])
    assert row["branch"] in ("L","H")
    low=row["branch"]=="L"
    assert row["action"]==("X_RO_2_FO" if low else high)
    assert row["steps"]==row["k"]==192 and row["tracks"]=={row["action"]:192}
    assert row["x"] is None and row["residual_used"]==low
    assert not row["dual"] and not row["local_used"]
    assert row["bank_bytes"]==n*BYTES
    assert row["maps_sha"]==control[ORIGINAL]["maps_sha"]==control[NO_MEAN]["maps_sha"]
    assert row["merger_sha"]==control["b6_m_bin"]["maps_sha"]==control[JOINT]["maps_sha"]
    assert row["gram_sha"]==control[JOINT]["gram_sha"]
    if name==ARMS[2]:
        assert row["maps_sha"]==base["maps_sha"]
    if row["action"]==JOINT:
        same(row,control[JOINT],[*VISUAL,*EVIDENCE])
    else:
        parent=control[gate]
        same(row,parent,EVIDENCE)


def audit(root,f):
    cfg=f["config"]
    assert cfg["arms"]==ARMS and cfg["extension"]=="live_cuts"
    assert cfg["k"]==192 and not (cfg["write_cache"] or cfg.get("cache_run") or cfg.get("reuse_index"))
    data={r["id"]:r for r in rows(cfg["samples"])}
    control=anchors(data,f)
    sizes={p:len(get(R/"bank"/p/"verified.json")["refs"]) for p in {product(r) for r in data.values()}}
    assert all(n in (12,32) for n in sizes.values())
    seen=set()
    report=defaultdict(Counter)
    for file in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream=iter(readlines(file))
        for first in stream:
            sid=first["id"]; rec=data[sid]
            assert sid not in seen
            seen.add(sid)
            group=control.pop(sid)
            for j,a in enumerate(ARMS):
                row=first if j==0 else next(stream)
                assert row["id"]==sid and row["arm"]==a
                one(row,group,sizes[product(rec)])
                report[rec["role"],rec["dataset"],a].update(
                    images=1,low=int(row["branch"]=="L"),transferred=row["bank_bytes"],
                    changed_from_p=int(row["branch"]!=group[ORIGINAL]["branch"]))
    assert not control and seen==data.keys()
    if not cfg["audit"]:
        assert len(data)==12221
        for role,expected in (("A",8),("calibration",32)):
            for a in ARMS:
                total=sum(v["changed_from_p"] for (g,_,k),v in report.items() if g==role and k==a)
                assert total==(expected if SPECS[a][0]==NO_MEAN else 0)
    file=root/"arm_checks.json"
    put(file,dict(images=len(data),matches=len(data)*len(ARMS),records=[
        dict(role=s,dataset=d,arm=a,**v) for (s,d,a),v in sorted(report.items())]))
    return dict(arm_rows=len(data)*len(ARMS),arm_checks=sha(file))

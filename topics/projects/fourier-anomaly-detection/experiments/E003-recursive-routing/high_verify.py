"""R26. Independent field/reassignment reconstruction, anchored to Q09, G18 and R19."""
from __future__ import annotations
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from arm_checks import same,eq_or_fail,EVIDENCE,VISUAL
from control import put,sha
from frontend import Product,P61
from map_store import Evidence,expand
from high_transfer import CONTROLS,ARMS,PARENTS,SPECS
from route_arms import row_signature
from runio import rows,product
from study import info,select_paths
from verify_run import readlines


def anchors(f,samples):
    anchors={key:{} for key in samples}
    for tag,names in (("G18",list(PARENTS.values())),("R19",["c18_p_j"])):
        root,_,receipt,files=info(tag)
        assert root.name in f["parent_run_ids"]
        if tag=="G18":
            assert f["cpu"][tag]["receipt"]==receipt["receipt"]
        for path in files:
            for x in readlines(path):
                sid=x["id"];a=x["arm"]
                if sid not in samples or a not in names:continue
                group=anchors[sid]
                if tag=="G18":
                    assert a not in group
                else:
                    assert "gram_sha" not in group[a]
                    same(x,group[a],(*EVIDENCE,*VISUAL,"branch","signals","action","maps_sha"))
                group[a]=x
    assert all(set(g)==set(PARENTS.values()) and "gram_sha" in g["c18_p_j"] for g in anchors.values())
    return anchors


def rebuild(a,z,mode):
    raw={"identity":a,"z":z,"shift":np.concatenate((z[288:],z[:288]))}[mode]
    rank=np.lexsort((np.arange(576),-raw))
    assigned=np.sort(a)[::-1][np.argsort(rank)]
    actual=np.lexsort((np.arange(576),-assigned))
    return rank,assigned,actual


@lru_cache(None)
def layer_stats(name):
    return Product(name,(),pin=False).stats[P61]["layers"]


def check_block(group,anchors,record,source):
    ref=anchors[PARENTS["j"]]
    static=anchors[PARENTS["a"]]
    same(ref,static,(*VISUAL,"signals","gate_arm","maps_sha","branch"))
    high=ref["branch"]=="H"
    if high:
        maps=expand(source.read(record,full=True)["maxima"])
        assert row_signature(maps)==ref["maps_sha"] and row_signature(maps[0])==ref["merger_sha"]
        loc,scale=layer_stats(product(record))
        z=((maps.astype(np.float64)[None]-loc)/scale).mean(axis=1)[0]
        a=maps[0]
        peaks=np.lexsort((np.arange(576),-z))[:2].tolist()
        control={rule:row_signature(np.asarray(anchors[key]["order"],dtype=np.int64))
                 for rule,key in PARENTS.items()}
    else:
        assert ref["branch"]=="L"
        same(ref,static,EVIDENCE)
    for arm,x in group.items():
        for other in (*anchors.values(),*group.values()):eq_or_fail(x,other)
        same(x,ref,("signals","branch","maps_sha","gate_arm","merger_sha","gram_sha"))
        mode,rule=SPECS[arm]
        if not high or mode=="identity":
            same(x,anchors[PARENTS[rule]],EVIDENCE)
        if not high:
            same(x,ref,("action","x","steps","tracks"))
            assert "assigned_sha" not in x
            continue
        assert x["action"]==arm and x["steps"]==(192 if rule=="j" else 0) and x["x"] is None
        assert x["control"]==control and x["histogram"]==row_signature(np.sort(a))
        assert x["z_sha"]==row_signature(z) and x["z_peaks"]==peaks and x["a_peaks"]==static["order"][:2]
        rank,assigned,actual=rebuild(a,z,mode)
        assert x["target_peaks"]==rank[:2].tolist() and x["actual_peaks"]==actual[:2].tolist()
        assert x["assigned_sha"]==row_signature(assigned) and x["moved"]==int((assigned!=a).sum())
        assert x["order"][0]==actual[0]
        if rule=="a":assert x["order"]==actual[:192].tolist()
        if x["actual_peaks"]!=x["target_peaks"]:assert x["tied_a"]>0
    return high


def audit(root,f):
    cfg=f["config"]
    assert cfg["arms"]==(CONTROLS+ARMS if cfg["audit"] else ARMS)
    assert cfg["audit"]==bool(not cfg.get("cache_run")) and {"Q09","R19"}<=set(cfg["requires"])
    data={r["id"]:r for r in rows(cfg["samples"])}
    ref=anchors(f,data)
    prior=cfg["repeat_parent"]
    earlier={}
    if prior:
        for path in select_paths([prior]):
            for r in readlines(path):
                if r["arm"] in cfg["arms"]:earlier[r["id"],r["arm"]]=r
    repeats=len(earlier);counts=defaultdict(Counter)
    with Evidence("Q09") as source:
        assert source.root.name in f["parent_run_ids"]
        for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
            stream=iter(readlines(path))
            for first in stream:
                sid=first["id"];rec=data[sid];group={}
                for j,arm in enumerate(cfg["arms"]):
                    row=next(stream) if j else first
                    assert (row["arm"],row["id"])==(arm,sid)
                    if (sid,arm) in earlier:
                        old=earlier.pop((sid,arm))
                        assert all(v==old[k] for k,v in row.items() if k!="readout_arm")
                    group[arm]=row
                high=check_block(group,ref.pop(sid),rec,source)
                counts[rec["dataset"],rec["role"]].update(images=1,high=int(high),low=int(not high))
    assert not earlier and not ref
    dest=root/"arm_checks.json"
    put(dest,dict(repeated=repeats,summary=[dict(dataset=d,role=r,**v) for (d,r),v in sorted(counts.items())]))
    return dict(arm_rows=len(data)*len(cfg["arms"]),repeated=repeats,arm_checks=sha(dest),
                independently_ranked=sum(x["high"] for x in counts.values()))

"""U20 acceptance. The post-hoc verifier alone may access the query witnesses."""
from collections import Counter, defaultdict
import numpy as np
from control import put, get, sha
from runio import rows,product
from verify_run import readlines
from study import path_for,select_paths
from arm_checks import same,VISUAL,EVIDENCE
from prefix_verify import references, MERGER, MIDDLE
from gate_replay import sha_array
import simple_gate as sg
import map_store as maps
import two_cell as simulation
import two_cell_router as live

ROUTE=(*VISUAL,*EVIDENCE,"branch","action","steps","x","n","text_rows")


def anchors(data):
    bank={};pred={}
    for row in readlines(path_for("D20","out/diagnostic.jsonl")):
        sid=row["id"]
        if sid in data:
            assert sid not in bank
            bank[sid]=row
    for file in select_paths(["G17"]):
        for row in readlines(file):
            sid=row["id"]
            if sid in data and row["arm"]==live.PARENT:
                assert sid not in pred
                pred[sid]=row
    assert pred.keys()==bank.keys()==data.keys()
    return bank,pred


def explicit_interval(prefix,p0,s,cells,model):
    # Rebuild lower and upper cell-by-cell with independent indexing and
    # archived prefix similarities rather than the worker's reduction.
    fields=np.stack([prefix,prefix])
    fields[0,1:]=0
    for t in range(3):
        for i,cell in enumerate(cells):
            for b,margin in enumerate((2.**-11,-2.**-11)):
                sim=np.maximum(p0[t,cell],s[t,4*i:4*i+4].astype(float)+margin)
                d=1.-np.clip(sim,-1,1).astype(np.float32)
                fields[b,t+1,cell]=d.max()
    risk,_=simulation.energy(fields,model)
    return tuple(map(float,risk))


def one(group,anchor,trace,ref,sim,model):
    idx,n,_,signature,_=ref
    assert n==len(sim) and len(idx)==8
    rest=sorted(set(range(n))-set(idx))
    fields=maps.expand(sim)
    first=maps.middle_only(sim,idx)
    risk,z=simulation.energy(np.stack([fields,first]),model)
    real,upper=map(float,risk)
    assert sha_array(fields)==anchor["maps_sha"]==trace["maps_sha"]
    assert real==trace["risk"]==anchor["signals"]["gate_value"] and upper==trace["upper"]
    assert anchor["branch"]==trace["branch"] and upper+live.GAP>=real
    cut=trace["decisions"][0]=="L"
    assert cut==(upper<live.T-live.GAP)
    ix=np.argsort(-z[1],kind="stable")[:2]
    prefix=sim[idx,576:].max(0).reshape(3,576,4)
    truth=sim[rest,576:].max(0).reshape(3,576,4)[:,ix,:].reshape(3,8)
    result={}
    for a in live.ARMS:
        row=group[a]
        same(row,anchor,ROUTE)
        assert row["bank_signature"]==signature and row["prefix_maps_sha"]==sha_array(first)
        assert row["merger_sha"]==sha_array(fields[0])
        assert row["tracks"]=={row["action"]:192} and not row["dual"] and not row["local_used"]
        assert row["residual_used"]==(row["branch"]=="L")
        entered=not cut and a!="u20_prefix"
        signals={"upper":upper}
        decisive="L" if cut else "?"
        error=0.
        if entered:
            assert row["checked_cells"]==ix.tolist()
            s=np.array(row["sparse"],dtype=np.float32)
            assert s.shape==truth.shape and np.isfinite(s).all()
            error=float(np.max(np.abs(s.astype(float)-truth)))
            assert error<=2.**-11
            low,high=explicit_interval(first,prefix,s,ix,model)
            assert high<=upper+live.GAP
            decisive=simulation.decide(low,high,real)
            signals.update(lower=low,tighter=high)
            ideal=trace["decisions"][simulation.ACTIONS.index("upper4")]
            assert decisive=="?" or decisive==ideal
        else:
            assert row["checked_cells"]==[] and row["sparse"] is None
        full=decisive=="?"
        scope="full" if full else ("prefix" if cut else "pair")
        if full:
            signals["gate_value"]=real
        else:
            assert decisive==anchor["branch"]
        assert row["signals"]==signals and row["signal_scope"]==scope
        assert row["early_exit"]==(not full)
        assert row["fallback"]==(entered and full)
        assert row["maps_sha"]==(anchor["maps_sha"] if full else None)
        assert row["prefix_n"]==8 and row["suffix_n"]==n-8
        cpu=a=="u20_host" and entered
        sent=full or (a=="u20_device" and entered)
        assert row["suffix_uploaded"]==sent
        assert row["host_query_bytes"]==61440*int(cpu)
        assert row["bank_bytes"]==n*MERGER+(n if sent else 8)*MIDDLE
        assert row["saved_bytes"]==(n-8)*MIDDLE*int(not sent)
        assert row["host_scan_min"]==(n-8)*MIDDLE*int(cpu)
        result[a]=dict(images=1,high=int(row["branch"]=="H"),prefix_exit=int(cut),
                       pair_low=int(entered and decisive=="L"),pair_high=int(entered and decisive=="H"),
                       pair_checked=int(entered),full=int(full),fallback=int(entered and full),
                       full_middle_bytes=n*MIDDLE,actual_upload=row["bank_bytes"],saved=row["saved_bytes"],
                       host_scan_min=row["host_scan_min"],host_query=row["host_query_bytes"],error=error)
    return result


def audit(root,f):
    cfg=f["config"]
    assert cfg["arms"]==live.ARMS and cfg["extension"]=="two_cell_router"
    assert cfg["support_plan"]==live.pr.config() and cfg["k"]==192
    assert not (cfg.get("cache_run") or cfg["write_cache"] or cfg.get("reuse_index"))
    data={r["id"]:r for r in rows(cfg["samples"])}
    archive,expected=anchors(data)
    ref=references()
    models,stamp=sg.prepare()
    assert stamp==get(path_for("G17","out/fits.json"))
    totals=defaultdict(Counter);peaks=defaultdict(float)
    with maps.Evidence("Q09") as ev:
        for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
            seq=iter(readlines(path))
            for first in seq:
                sid=first["id"]; record=data[sid]; name=product(record)
                assert ev.index[sid]["visual"]==first["visual_hash"]
                sim=ev.read(record,full=True)["maxima"]
                group={a:(first if j==0 else next(seq)) for j,a in enumerate(live.ARMS)}
                assert all(r["id"]==sid and r["arm"]==a for a,r in group.items())
                result=one(group,expected.pop(sid),archive.pop(sid),ref[name],sim,models[name]["p"])
                for a,v in result.items():
                    key=record["dataset"],record["role"],a
                    peaks[key]=max(peaks[key],v.pop("error"))
                    totals[key].update(v)
    assert not archive and not expected
    records=[]
    for key,v in sorted(totals.items()):
        assert v["prefix_exit"]+v["pair_low"]+v["pair_high"]+v["full"]==v["images"]
        d,r,a=key
        records.append(dict(dataset=d,role=r,arm=a,max_error=peaks[key],
                            saved_pct=100*v["saved"]/v["full_middle_bytes"],**v))
    file=root/"arm_checks.json"
    put(file,dict(images=len(data),totals=records))
    return dict(arm_rows=len(data)*len(live.ARMS),arm_checks=sha(file))

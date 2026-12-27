"""G14. Change where a compact reference library is used, keeping evidence traceable."""
from pathlib import Path
import sys
import numpy as np
import compact_action as act
import compact_gate as gate
import reference_gate as rg
import map_store as maps
import binary_inputs as inp
from switches import blocks,INPUT,MATCH
from study import get,info,sha,path_for,check_stop,R
from runio import product
from paired import write

CAPS=(8,16)
CODES=("fff","sfs","ssf","ofs","sss")
ARMS=[f"r14_r{c}_{code}" for c in CAPS for code in CODES]
PARENTS=["R01","G06","D01","D09","Q09","G09","R14"]


def fit(evidence):
    settings,full=rg.prepare("G09",evidence)
    assert full==get(path_for("G09","out/fits.json"))
    taps=get(path_for("D09","out/summary.json"))["products"]
    report={};trained={}
    for name,(anchor,prior,order) in settings.items():
        folder=R/"bank"/name
        stamp=get(folder/"verified.json")
        assert sha(folder/"loo_pairs.npy")==stamp["files"]["loo_pairs.npy"]["sha"]
        pairs=np.load(folder/"loo_pairs.npy",allow_pickle=False)
        normal=np.load(folder/"normal.npy",allow_pickle=False)
        ds=[]
        for tap in maps.TAPS:
            source=path_for("D09",f"out/{name}/tap{tap}.npy")
            assert sha(source)==taps[name]["taps"][str(tap)]["sha"]
            ds.append(np.load(source,allow_pickle=False))
        check_stop()
        report[name]={}
        for c in CAPS:
            idx=sorted(order["methods"]["random"]["order"][:c])
            fits=gate.train(normal,pairs,ds,idx)
            params={k:rg.as_list(v) for k,v in fits.items()}
            assert params["fs"]==rg.as_list(prior[f"r09_r{c}_loo"])
            if c>=len(normal):
                assert all(v==rg.as_list(anchor["p"]) for v in params.values())
            report[name][str(c)]=dict(idx=idx,fits=params)
            trained[name,c]=idx,fits
    return settings,trained,report


def action(row,arm,decision,field):
    branch,method,signals=decision
    assert (branch,method) in (("L",inp.LOW),("H",inp.HIGH)) and row["action"]==method
    assert row["steps"]==192 and row["branch"]=="single"
    entry=inp.copy_action(dict(row,arm=method),arm,branch=="H",method,signals)
    entry["source_arm"]=row["arm"]
    entry["maps_sha"]=rg.gate.sha_array(field)
    assert all(entry[k]==row[k] for k in MATCH)
    return entry


def derive(item,original,anchors,old,measured,sim,settings,fits):
    name=product(item)
    full=maps.expand(sim)
    rg.check_anchors(full,settings[name][0],anchors)
    baseline=anchors["p"]
    decision=tuple(baseline[k] for k in ("branch","action","signals"))
    for row in measured.values():
        assert all(row[k]==baseline[k] for k in INPUT)
    for cap in CAPS:
        idx,params=fits[name,cap]
        low=measured[f"a14_r{cap}_l"];high=measured[f"a14_r{cap}_h"]
        a=act.decode_a(low)
        assert low["maps_sha"]==high["maps_sha"]
        assert low["bank_signature"]==high["bank_signature"] and low["search_n"]==len(idx)
        middle=maps.middle_only(sim,idx)
        fields=gate.fields(full,middle,a)
        choices=gate.evaluate(full,middle,a,params)
        # R09 changes just the intermediate layers. Keep its exact original readout.
        code09=f"r09_r{cap}_loo"
        reconstructed=rg.emit(code09,fields["fs"],params["fs"],original)
        assert reconstructed==old[code09]
        for code in CODES:
            branch=decision if code=="ofs" else choices[code[:2]]
            field=full if code=="ofs" else fields[code[:2]]
            row=original[branch[1]] if code[-1]=="f" else (low if branch[0]=="L" else high)
            entry=action(row,f"r14_r{cap}_{code}",branch,field)
            if len(idx)==len(sim):
                assert branch==decision and all(entry[k]==baseline[k] for k in (*MATCH,"action","maps_sha"))
            yield entry


def main(file):
    state=get(file);cfg=state["config"];out=file.parent/"out"
    assert cfg["parents"]==PARENTS and cfg["arms"]==ARMS and cfg["pred"]==["R01","G06"]
    assert cfg["samples"]==["support","A","calibration"] and cfg["kind"]=="replay"
    for tag in ("G09","R14"):
        root,frozen,status,files=info(tag)
        assert root.name in state["parents"] and state["receipts"][tag]==status["receipt"]
        samples=state["samples"]
        assert frozen["samples"]=={k:v for k,v in samples.items() if tag=="G09" or k!="support"}
        if tag=="R14":
            assert frozen["config"]["arms"]==act.ARMS and frozen["config"]["extension"]=="compact_action"
            actual={}
            for sid,rows in blocks(files,act.ARMS):
                assert sid not in actual
                actual[sid]=rows
            assert len(actual)==12221
        else:
            assert frozen["config"]["maps"]=="Q09" and set(frozen["receipts"])==set(PARENTS[:5])
            assert all(state["receipts"][k]==v for k,v in frozen["receipts"].items())
            old=blocks(files,list(rg.SUBSETS))
    with maps.Evidence("Q09") as evidence, inp.Replay(out,ARMS) as replay:
        settings,trained,report=fit(evidence)
        write(out/"fits.json",report)
        for i,((item,base,anchors),(sid,original)) in enumerate(zip(inp.sources(state),old,strict=True),1):
            assert sid==item["id"]
            sim=evidence.read(item,full=True)["maxima"]
            assert evidence.index[sid]["visual"]==anchors["p"]["visual_hash"]
            replay.emit(item,derive(item,base,anchors,original,actual.pop(sid),sim,settings,trained))
            if i%500==0:
                check_stop();print(i,flush=True)
    assert not actual
    replay.finish(state,original_gates=12221*4,verified_middle=12221*2,raw_small_maps=12221*2)


if __name__=="__main__":
    main(Path(sys.argv[1]))

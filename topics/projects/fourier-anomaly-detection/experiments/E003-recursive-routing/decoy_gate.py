"""Q09's predeclared nomination image and grid controls, with G10 as witness."""
from pathlib import Path
import sys
import numpy as np
import map_store as maps
import binary_inputs as inp
import reference_gate as rg
from runio import product,grouped,rows
from study import get,sha,path_for,check_stop,info,R
from paired import write
from switches import blocks

KINDS=("grid_shift","image_shift","both_shift")
F={f"r10_{key}_{kind}":tuple(maps.FEATURES.index(f"{kind}_{t}") for t in taps)
   for key,taps in (("p",maps.TAPS),("s",(16,))) for kind in KINDS}
PARENTS=["R01","G06","D01","D09","Q09","G10","S10"]


def derive(group,full,aux,params):
    for arm,idx in F.items():
        x=rg.join(full[0],aux,idx)
        yield rg.emit(arm,x,params[arm],group)


def main(path):
    frozen=get(path);cfg=frozen["config"]
    assert cfg["parents"]==PARENTS and cfg["arms"]==list(F) and cfg["pred"]==["R01","G06"]
    assert cfg["samples"]==["support","A","calibration"] and cfg["kind"]=="replay"
    root,source,receipt,files=info("G10")
    assert source["samples"]==frozen["samples"] and receipt["receipt"]==frozen["receipts"]["G10"]
    assert source["config"]["maps"]=="Q09" and set(source["receipts"])==set(PARENTS[:5])
    assert all(frozen["receipts"][t]==v for t,v in source["receipts"].items())
    parent=blocks(files,list(rg.LAYER_SPECS))
    folder=path.parent/"out"
    params={};fits={}
    with maps.Evidence("Q09") as evidence,inp.Replay(folder,list(F)) as replay:
        anchors,prior=rg.prepare("G10",evidence)
        assert prior==get(path_for("G10","out/fits.json"))
        for name,refs in grouped(rows(["support"])).items():
            merger=np.load(R/"bank"/name/"normal.npy",allow_pickle=False)[:,0,:]
            aux=np.stack([evidence.read(r,shortcut=True)["aux"] for r in refs])
            params[name]={};fits[name]={}
            for arm,idx in F.items():
                x=rg.join(merger,aux,idx)
                stat=rg.estimate(x)
                params[name][arm]=stat
                fits[name][arm]=dict(stats=rg.as_list(stat),digest=rg.gate.sha_array(x),channels=idx)
        write(folder/"fits.json",fits)
        for i,((rec,group,gates),(sid,previous)) in enumerate(zip(inp.sources(frozen),parent,strict=True)):
            if i%500==0:check_stop()
            assert sid==rec["id"] and evidence.index[sid]["visual"]==group[inp.LOW]["visual_hash"]
            values=evidence.read(rec,full=True,shortcut=True)
            full=maps.expand(values["maxima"]);aux=values["aux"]
            name=product(rec)
            ver,old,_=anchors[name]
            rg.check_anchors(full,ver,gates)
            for key in ("p","s"):
                for kind in ("near","roll"):
                    arm=f"r10_{key}_{kind}"
                    x=rg.join(full[0],aux,rg.LAYER_SPECS[arm][1])
                    assert rg.emit(arm,x,old[arm],group)==previous[arm]
            replay.emit(rec,derive(group,full,aux,params[name]))
    replay.finish(frozen,anchor_checks=4*12221,repeated=4*12221,support_products=len(params))


if __name__=="__main__":
    main(Path(sys.argv[1]))

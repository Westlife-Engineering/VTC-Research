"""R18. Cross R17 gating with the two independently executed high actions."""
from pathlib import Path
import sys
import dual_memory as dm
import simple_gate as sg
import binary_inputs as inp
from study import get,path_for,info,check_stop
from switches import blocks as stream, MATCH

PARENTS=dm.PARENTS+["G15","G17"]
ARMS={f"c18_{b}_{name}":(b,high) for b in ("p","s") for name,high in (("j","j12_joint"),("a","A192"))}


def combine(original,trajectory,reduced):
    for arm,(bg,high) in ARMS.items():
        ref=reduced[f"e17_{bg}_no_mean"]
        flag=ref["branch"]=="H"
        assert ref["branch"] in ("L","H")
        old=inp.HIGH if flag else inp.LOW
        assert ref["action"]==old and all(original[old][k]==ref[k] for k in inp.SOURCE)
        action=high if flag else inp.LOW
        physical=action=="j12_joint"
        row=trajectory[action] if physical else original[action]
        result=inp.copy_action(row,arm,flag,action,ref["signals"])
        result.update(maps_sha=ref["maps_sha"],gate_arm=ref["arm"],action_source="R12" if physical else "R01")
        assert all(result[k]==row[k] for k in MATCH)
        yield result


def main(path):
    state=get(path);cfg=state["config"]
    assert cfg["parents"]==cfg["pred"]==PARENTS and cfg["arms"]==list(ARMS)
    assert cfg["samples"]==["A","calibration"] and cfg["kind"]=="replay"
    result=[]
    for tag,arms in (("G15",dm.ARMS),("G17",sg.ARMS)):
        root,frozen,status,files=info(tag)
        assert root.name in state["parents"] and status["receipt"]==state["receipts"][tag]
        assert all(frozen["samples"][k]==v for k,v in state["samples"].items())
        assert all(frozen["receipts"][t]==state["receipts"][t] for t in set(frozen["receipts"])&set(PARENTS))
        if tag=="G15":
            ids,specs=dm.registry(frozen)
        result.append(stream(files,list(arms)))
    audit={t:[] for t in dm.PARENTS}
    sources=[dm.jd.blocks(specs[t][0],ids,specs[t][1],audit,t,check_stop) for t in dm.PARENTS]
    with inp.Replay(path.parent/"out",list(ARMS)) as report:
        for (sid,*values),(t,prior),(v,reduced) in zip(dm.align(*sources),*result,strict=True):
            assert sid==v==t
            assert prior=={r["arm"]:r for r in dm.derive(ids[sid],*values)}
            orig,_,trajectories,_=values
            report.emit(ids[sid],combine(orig,trajectories,reduced))
    report.finish(state,checked=len(ids)*12,controls=dm.PARENTS,sources=audit)


if __name__=="__main__":
    main(Path(sys.argv[1]))

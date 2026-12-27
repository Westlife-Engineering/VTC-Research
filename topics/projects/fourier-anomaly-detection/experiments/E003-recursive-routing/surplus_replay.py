"""R33. One fixed gate. Verify both high paths and every replacement from real trajectories."""
from __future__ import annotations
from pathlib import Path
import sys
from control import get
from runio import rows
from verify_run import readlines
from study import select_paths,check_stop,info
from arm_checks import same,VISUAL,EVIDENCE,eq_or_fail
import binary_inputs as inp
from surplus_router import MODES,D
from switches import blocks

HIGH={"j":"m15_p_lf_j","ub":"b6_p_bin"}
TRACES={**{a:a for a in MODES},"d":D}
ARMS={a+"_"+key:(action,parent) for a,action in TRACES.items() for key,parent in HIGH.items()}
PARENTS=["G06","R19","R12","G15","R33"]


def anchors(samples,receipts):
    data={k:{} for k in samples}
    for tag,wanted in (("R19",[HIGH["j"]]),("G06",[HIGH["ub"]]),("R12",[D]),("G15",["m15_p_d_j","m15_p_d_ub"])):
        _,_,receipt,files=info(tag)
        assert receipt["receipt"]==receipts[tag]
        for path in files:
            for r in readlines(path):
                if r["arm"] not in wanted:continue
                sid=r["id"]
                assert sid in samples and r["arm"] not in data[sid]
                data[sid][r["arm"]]=r
    for each in data.values():
        ub=each[HIGH["ub"]];j=each[HIGH["j"]]
        same(j,ub,(*VISUAL,"signals","branch","maps_sha"))
        if ub["branch"]=="L":
            assert ub["action"]==j["action"]==inp.LOW
            same(j,ub,EVIDENCE)
        else:
            assert ub["branch"]=="H" and ub["action"]==inp.HIGH and j["action"]=="j12_joint"
        same(j,each[D],("gram_sha",))
        assert each[D]["maps_sha"]==j["merger_sha"]
    return data


def derive(values,original):
    for name,(action,parent) in ARMS.items():
        control=original[parent]
        high=control["branch"]=="H"
        raw=original[D] if action==D else values[action]
        source=control if high else raw
        eq_or_fail(raw,control)
        assert raw["branch"]=="single" and raw["action"]==action
        out={k:source[k] for k in inp.SOURCE}
        out.update(arm=name,action=source["action"],branch=control["branch"],signals=control["signals"],
                   x=None,maps_sha=control["maps_sha"],parent=parent,action_source=parent if high else action)
        same(out,source,(*VISUAL,*EVIDENCE,"readout_arm"))
        if action==D:
            same(out,original["m15_p_"+name],(*VISUAL,*EVIDENCE,"signals","branch","action"))
            # Already scored via G15. Publish this witness from the R19/G06 gates to
            # retain the full field signature and enable unchanged-side diagnostics.
        yield out


def main(path):
    state=get(path);cfg=state["config"]
    assert cfg["pred"]==cfg["parents"]==PARENTS and cfg["arms"]==list(ARMS)
    samples={s["id"]:s for s in rows(cfg["samples"])}
    originals=anchors(samples,state["receipts"])
    assert info("R33")[2]["receipt"]==state["receipts"]["R33"]
    with inp.Replay(path.parent/"out",list(ARMS)) as replay:
        for i,(sid,values) in enumerate(blocks(select_paths(["R33"]),MODES)):
            if i%500==0:check_stop()
            replay.emit(samples[sid],derive(values,originals.pop(sid)))
    assert not originals
    replay.finish(state,original_gates=len(samples)*2,matched_D=len(samples)*2,new_forwards=0)


if __name__=="__main__":main(Path(sys.argv[1]))

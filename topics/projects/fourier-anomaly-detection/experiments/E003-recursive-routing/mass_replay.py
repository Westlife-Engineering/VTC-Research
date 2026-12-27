"""R25. Hold the complete PKB gate, replacing only the low action."""
from __future__ import annotations
from pathlib import Path
import sys

from control import get
from runio import rows
from verify_run import readlines
from study import select_paths,check_stop
from arm_checks import same,VISUAL,EVIDENCE
import binary_inputs as inp
from mass_router import MODES
from switches import blocks

HIGH={"j":"m15_p_lf_j","ub":"b6_p_bin"}
ARMS={a+"_"+key:(a,parent) for a in MODES for key,parent in HIGH.items()}


def anchors(samples):
    data={k:{} for k in samples}
    for tag,arm in (("G15",HIGH["j"]),("G06",HIGH["ub"])):
        for path in select_paths([tag]):
            for r in readlines(path):
                if r["arm"]!=arm:continue
                sid=r["id"]
                assert sid in samples and arm not in data[sid]
                data[sid][arm]=r
    for each in data.values():
        ub=each[HIGH["ub"]];j=each[HIGH["j"]]
        same(j,ub,(*VISUAL,"signals","branch"))
        if ub["branch"]=="L":
            assert ub["action"]==j["action"]==inp.LOW
            same(j,ub,EVIDENCE)
        else:
            assert ub["branch"]=="H" and ub["action"]==inp.HIGH and j["action"]=="j12_joint"
    return data


def derived(values,original):
    for arm,(a,parent) in ARMS.items():
        control=original[parent]
        high=control["branch"]=="H"
        current=control if high else values[a]
        same(values[a],control,VISUAL)
        assert current["action"]==(control["action"] if high else a)
        out=inp.copy_action(values[a],arm,False,a,control["signals"]) if not high else {
            **{k:current[k] for k in inp.SOURCE}, "arm":arm,"branch":"H","action":current["action"],
            "signals":control["signals"],"x":None}
        out.update(gate_arm=HIGH["ub"],parent=parent,action_source=parent if high else a)
        same(out,current,(*VISUAL,*EVIDENCE,"readout_arm"))
        yield out


def main(path):
    state=get(path);cfg=state["config"]
    assert cfg["pred"]==cfg["parents"]==["G06","G15","R25"] and cfg["arms"]==list(ARMS)
    samples={s["id"]:s for s in rows(cfg["samples"])}
    originals=anchors(samples)
    with inp.Replay(path.parent/"out",list(ARMS)) as replay:
        for i,(sid,values) in enumerate(blocks(select_paths(["R25"]),MODES)):
            if i%500==0:check_stop()
            replay.emit(samples[sid],derived(values,originals.pop(sid)))
    assert not originals
    replay.finish(state,original_gates=len(samples)*2)


if __name__=="__main__":
    main(Path(sys.argv[1]))

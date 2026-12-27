"""R71. Match expansion against repeated R27 random-eight; only the residual image set changes."""
from configure import setup,indexed
from control import get,sha,R
from designs import P,M,write,paired
from study import path_for
from stage_b01 import impact
from stage_prototype import CODE as PREREQUISITES
from direction_router import ARMS,ANCHOR,PARENT
from direction_verify import metadata
from verify_run import state_for
import one_side

DOC="records/R71.md"
CODE=[*PREREQUISITES,"stage_direction.py","direction_verify.py","test_direction_router.py",
      "DIRECTION_ROUTER.md","online_equivalence.py","partial_hold.py","test_partial_hold.py"]


def main():
    assert sha(R/"build/joint_v1.so")==state_for("R19")[1]["assets"][str(R/"build/joint_v1.so")]
    paths=[path_for(t,"out/orders.json") for t in ("D01","D71")]
    assert len(metadata(get(paths[-1])))==27
    base=["build/joint_v1.so","logs/direction-router-01.log",*(str(p.relative_to(R)) for p in paths)]
    for name,prev,part in (("R71s",None,"smoke"),("R71v","R71s","regression"),("R71","R71v",None)):
        opts={} if part else indexed()
        opts["cpu_parents"]=["D01","D71",*opts.get("cpu_parents",[])]
        assets=base+([] if part else [opts["reuse_index"]["path"]])
        setup(name,["R01","R19","R27"]+([prev] if prev else []),ARMS,decision=DOC,round_id="R71",
              samples=[part] if part else None,extension="direction_router",extra=CODE,assets=assets,
              cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500_000_000 if part else 2_000_000_000,check_arms=True,repeat_parent=prev,**opts)
    random,cover,identity,direction=ARMS
    local=[(random,ANCHOR),(random,PARENT)]
    local.extend((a,b) for a in (cover,identity,direction) for b in (PARENT,ANCHOR,"r27_full1","r27_small1","r27_mean"))
    local.extend([(identity,cover),(direction,identity),(direction,cover)])
    pairs=local+[(a,b) for a in ARMS for b in (P,M,"ag","A192","b6_p_bin")]
    paired("S71",["R01","G06","R19","R27","R71"],DOC,pairs,amount=2_000_000_000)
    impact("S71",risk=True)
    write("D71h",one_side.config("S71","D71h",local,"L"))


if __name__=="__main__":main()

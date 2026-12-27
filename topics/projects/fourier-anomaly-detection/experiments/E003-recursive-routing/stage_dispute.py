"""Matched counts and two crossed choices of which high-branch disagreement to retain."""
from configure import setup,indexed
from designs import P,M,paired,write
from stage_b01 import impact
from study import path_for
from control import R
from disputed import PARENT,STATIC,ARMS
from dispute_router import CHECKS
import one_side

DOC="records/R28.md"
CODE=["dispute_router.py","dispute_audit.py","disputed.py","test_disputed.py","test_dispute_router.py",
      "live_cuts.py","binary_gate.py","gate_replay.py","stage_dispute.py","joint.cpp","joint.py",
      "arm_checks.py","paired.py","map_store.py","tables.py","study.py","reuse.py","one_side.py","impact.py"]


def main():
    sources=[path_for("D28p","out/"+k) for k in ("summary.json","witness.json")]
    sources.append(sources[0].parent.parent/"receipt.json")
    resources=["logs/pair-space-02.log","build/joint_v1.so"]+[str(s.relative_to(R)) for s in sources]
    for name,prior,group in (("R28s",None,"smoke"),("R28v","R28s","regression"),("R28","R28v",None)):
        x={} if group else indexed()
        x["cpu_parents"]=["G18","D28p",*x.get("cpu_parents",[])]
        assets=resources+([] if group else [x["reuse_index"]["path"]])
        setup(name,["R01","R19"]+([prior] if prior else []),CHECKS+ARMS if group else ARMS,
              decision=DOC,round_id="R28",samples=[group] if group else None,extension="dispute_router",
              extra=CODE,assets=assets,cache=not group,audit=bool(group),workers=6 if group=="smoke" else 8,
              amount=500000000 if group else 2000000000,check_arms=True,repeat_parent=prior,**x)
    nn,nf,fn,ff,top,blind=ARMS
    direct=[(nn,ff),(nf,fn),(nn,fn),(nf,ff),(nn,nf),(fn,ff),(top,blind)]
    direct.extend((a,b) for a in (nn,nf,fn,ff) for b in (top,blind))
    direct.extend((a,b) for a in ARMS for b in (PARENT,STATIC))
    pairs=direct+[(a,b) for a in ARMS for b in ("b6_p_bin",P,M,"ag","A192")]
    paired("S28",["R01","G06","G18","R28"],DOC,pairs,{"S_near_J_near":[ff,nf,fn,nn]})
    impact("S28",risk=True)
    write("D28h",one_side.config("S28","D28h",direct,"H"))
    write("D28d",dict(name="D28d",kind="analysis",program="dispute_effects.py",pred=["R28","G18"],
          parents=["S28","R28","G18","Q09","D28p","D28h"],samples=["A","calibration"],
          decision=DOC,code=["tables.py","paired.py","disputed.py","map_store.py"],
          outputs=["summary.json","geometry.csv","peak.csv","products.csv"],reserve_bytes=50000000))


if __name__=="__main__":main()

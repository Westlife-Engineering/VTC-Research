"""Frozen R26 factorial and high-field diagnostics."""
from configure import setup,indexed
from designs import paired,write,P,M
from stage_b01 import impact
from high_transfer import SPECS,ARMS,CONTROLS,PARENTS
from control import R,sha,get
from verify_run import state_for

DOC="records/R26.md"
CODE=["stage_transfer.py","high_transfer.py","high_verify.py","test_high_transfer.py",
      "live_cuts.py","binary_gate.py","gate_replay.py","map_store.py","paired.py",
      "study.py","arm_checks.py","reuse.py","test_joint.py","test_live_cuts.py","joint.py","joint.cpp"]


def build():
    assert sha(R/"build/joint_v1.so")==state_for("R12")[1]["assets"][str(R/"build/joint_v1.so")]
    for name,prior,part in (("R26s",None,"smoke"),("R26v","R26s","regression"),("R26","R26v",None)):
        ext={} if part else indexed()
        ext["cpu_parents"]=["G18"]+ext.get("cpu_parents",[])
        assets=["build/joint_v1.so","logs/transfer-check-01.log"]
        if not part:assets.append(ext["reuse_index"]["path"])
        setup(name,["R01","R19","Q09"]+([prior] if prior else []),CONTROLS+ARMS if part else ARMS,
              decision=DOC,round_id="R26",samples=[part] if part else None,extension="high_transfer",
              extra=CODE,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500000000 if part else 1000000000,check_arms=True,repeat_parent=prior,**ext)
    pairs=[];facts={};specific=[]
    ra,rj=PARENTS["a"],PARENTS["j"]
    for arm in ARMS:
        parent=PARENTS[SPECS[arm][1]]
        specific.append((arm,parent))
        pairs.extend((arm,control) for control in (parent,rj,"ag","A192","b6_p_bin","X_RO_2_FO","j12_joint",P,M))
    for mode in ("z","shift"):
        s,j=("r26_"+mode+"_"+k for k in ("a","j"))
        specific.append((j,s))
        facts[mode+"_vs_identity"]=[ra,s,rj,j]
    for k in ("a","j"):
        specific.append(("r26_z_"+k,"r26_shift_"+k))
    facts["z_vs_shift"]=["r26_shift_a","r26_z_a","r26_shift_j","r26_z_j"]
    pred=["R01","R12","G06","G18","R26"]
    paired("S26",pred,DOC,pairs+specific,facts)
    impact("S26",risk=True)
    write("D26p",dict(name="D26p",kind="analysis",program="high_peaks.py",decision=DOC,
          parents=["R26","G18"],pred=["R26","G18"],samples=["A","calibration"],
          code=["paired.py","tables.py","stage_transfer.py","high_transfer.py","route_arms.py",
                "frontend.py","minimal.py","live_cuts.py","binary_gate.py","gate_replay.py","joint.py"],
          outputs=["summary.json","peaks.csv","products.csv"],reserve_bytes=50000000))
    return specific


if __name__=="__main__":
    import sys
    match=build()
    if "extra" in sys.argv:
        import one_side
        write("D26h",one_side.config("S26","D26h",match,"H"))

"""R47 quality protocol. Equal number of Z-exclusive cells in each of three crosses."""
from configure import setup,indexed
from designs import paired,write,P,M
from stage_b01 import impact
from anchor_cross import ALL,ARMS,S,T,PARENT,LOCK_A,LOCK_Z,LOCAL,REMOTE,BLIND
import one_side

DOC="records/R47.md"
CODE=["stage_anchor_cross.py","anchor_cross_verify.py","ANCHOR_CROSS.md",
      "test_anchor_cross.py","test_anchor_cross_verify.py","disputed.py","online_equivalence.py",
      "high_verify.py","high_transfer.py","live_cuts.py","binary_gate.py","gate_replay.py",
      "map_store.py","paired.py","study.py","arm_checks.py","reuse.py","joint.py","joint.cpp"]


def main():
    for name,prior,part in (("R47s",None,"smoke"),("R47v","R47s","regression"),("R47","R47v",None)):
        ext={} if part else indexed()
        ext["cpu_parents"]=["G18"]+ext.get("cpu_parents",[])
        assets=["build/joint_v1.so","logs/anchor-cross-01.log"]
        if not part:assets.append(ext["reuse_index"]["path"])
        setup(name,["R01","R19","Q09","R26"]+([prior] if prior else []),ALL if part else ARMS,
              decision=DOC,round_id="R47",samples=[part] if part else None,extension="anchor_cross",
              extra=CODE,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500000000 if part else 1600000000,check_arms=True,repeat_parent=prior,**ext)
    direct=[(a,b) for a in ARMS for b in (S,T,PARENT)]
    direct.extend([(LOCK_Z,LOCK_A),(LOCAL,REMOTE),(LOCAL,BLIND),(REMOTE,BLIND)])
    direct.extend((a,b) for a in (LOCAL,REMOTE,BLIND) for b in (LOCK_A,LOCK_Z))
    controls=[(a,b) for a in ARMS for b in ("b6_p_bin",P,M,"ag","A192")]
    paired("S47",["R01","G06","G18","R26","R47"],DOC,direct+controls)
    impact("S47",risk=True)
    write("D47h",one_side.config("S47","D47h",direct,"H"))


if __name__=="__main__":main()

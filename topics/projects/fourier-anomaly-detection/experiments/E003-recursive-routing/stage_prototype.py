"""R27. Frozen low-only effects of neighborhood count, reference set and prototype assignment."""
from configure import setup,indexed
from designs import paired,write,P,M
from control import R,sha,get
from study import path_for
from verify_run import state_for
from stage_b01 import impact
from low_prototype import CHECK,ARMS,PARENT
import one_side

DOC="records/R27.md"
CODE=["stage_prototype.py","prototype_memory.py","low_prototype.py","low_verify.py","test_low_prototype.py",
      "test_prototype_memory.py","PROTOTYPE.md","tracks.py","test_tracks.py","TRACKS.md","study.py",
      "joint.py","joint.cpp","test_joint.py","live_cuts.py","binary_gate.py","gate_replay.py","paired.py",
      "arm_checks.py","reuse.py","one_side.py","impact.py","tables.py"]


def build():
    assert sha(R/"build/joint_v1.so")==state_for("R12")[1]["assets"][str(R/"build/joint_v1.so")]
    summary=path_for("D27a","out/summary.json")
    desc=get(summary)["products"]
    inputs=[summary,summary.parent.parent/"receipt.json"]
    for product,v in sorted(desc.items()):
        path=path_for("D27a","out/"+product+".safetensors")
        assert sha(path)==v["sha256"] and path.parent.parent==summary.parent
        inputs.append(path)
    assert len(inputs)==29
    base=["build/joint_v1.so","logs/low-probe-02.log",*(str(p.relative_to(R)) for p in inputs)]
    for name,prior,part in (("R27s",None,"smoke"),("R27v","R27s","regression"),("R27","R27v",None)):
        ext={} if part else indexed()
        ext["cpu_parents"]=["D27a"]+ext.get("cpu_parents",[])
        assets=base+([] if part else [ext["reuse_index"]["path"]])
        setup(name,["R01","R19"]+([prior] if prior else []),[CHECK,*ARMS] if part else ARMS,
              decision=DOC,round_id="R27",samples=[part] if part else None,extension="low_prototype",
              extra=CODE,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500000000 if part else 2000000000,check_arms=True,repeat_parent=prior,**ext)
    full1,small10,small1,mean,shift,zero=ARMS
    inside=[(a,PARENT) for a in ARMS]
    inside.extend([(small1,full1),(small1,small10),(mean,full1),(mean,small1),(mean,small10),
                   (mean,shift),(full1,zero),(small1,zero),(mean,zero),(shift,zero)])
    pairs=inside+[(a,b) for a in ARMS for b in (P,M,"b6_p_bin","ag","A192","uniform")]
    facts={"small_by_single":[PARENT,small10,full1,small1]}
    paired("S27",["R01","G06","R19","R27"],DOC,pairs,facts)
    impact("S27",risk=True)
    write("D27h",one_side.config("S27","D27h",inside,"L"))


if __name__=="__main__":
    build()

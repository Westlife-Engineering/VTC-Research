"""R79. All rows at lower bit depth, independently intervene on indexing and averaging."""
from configure import setup,indexed
from control import E,R,get,sha
from designs import P,M,write,paired
from study import path_for
from stage_b01 import impact
from stage_direction import CODE as PREREQUISITES
from code_router import ARMS,ALL,PARENT,ANCHOR
from code_verify import metadata
from verify_run import state_for
import one_side

DOC="records/R79.md"
CODE=[*PREREQUISITES,"direction_router.py","merger_codes.py","code_bank.py","stage_codes.py",
      "code_verify.py","test_code_router.py","CODE_ROUTER.md","test_merger_codes.py",
      "MERGER_CODES.md","test_code_bank.py"]


def main():
    assert sha(R/"build/joint_v1.so")==state_for("R19")[1]["assets"][str(R/"build/joint_v1.so")]
    assert all((E/f).is_file() for f in CODE)
    path=path_for("D79","out/orders.json")
    assert len(metadata(get(path),path))==27
    base=["build/joint_v1.so","logs/code-router-02.log",str(path.relative_to(R))]
    for name,prev,part in (("R79s",None,"smoke"),("R79v","R79s","regression"),("R79","R79v",None)):
        opts={} if part else indexed()
        opts["cpu_parents"]=["D79",*opts.get("cpu_parents",[])]
        assets=base+([] if part else [opts["reuse_index"]["path"]])
        setup(name,["R01","R19","R27"]+([prev] if prev else []),ALL if part else ARMS,decision=DOC,
              round_id="R79",samples=[part] if part else None,extension="code_router",extra=CODE,
              assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500_000_000 if part else 3_000_000_000,check_arms=True,repeat_parent=prev,**opts)
    raw,mixed,raw8,mixed8,index,center=ARMS
    local=[(a,b) for a in ARMS for b in (PARENT,ANCHOR,"r71_random","r71_direction","r74_vote","r74_vote_quota")]
    local.extend([(mixed,raw),(mixed8,raw8),(mixed8,mixed),(raw8,raw),(mixed,index),(mixed,center),(index,center)])
    pairs=local+[(a,b) for a in ARMS for b in (P,M,"ag","A192","b6_p_bin")]
    paired("S79",["R01","G06","R19","R27","R71","R74","R79"],DOC,pairs,
           {"mix_bits":[raw,mixed,raw8,mixed8],"lookup_center":[PARENT,index,center,mixed]},amount=3_000_000_000)
    impact("S79",risk=True)
    write("D79h",one_side.config("S79","D79h",local,"L"))


if __name__=="__main__":main()

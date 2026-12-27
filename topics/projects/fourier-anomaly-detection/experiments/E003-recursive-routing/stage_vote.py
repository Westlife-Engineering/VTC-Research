"""R74. Fix the LF row budget and compare pooled or equal counts per donor image."""
from configure import setup,indexed
from control import E,R,get,sha
from designs import P,M,write,paired
from study import path_for
from stage_b01 import impact
from stage_direction import CODE as PREREQUISITES
from vote_router import ARMS,ALL,INPUTS,CONTROL,PARENT
from vote_verify import metadata
from verify_run import state_for
import one_side

DOC="records/R74.md"
CODE=[*PREREQUISITES,"direction_router.py","stage_vote.py","vote_verify.py","test_vote_router.py",
      "VOTE_ROUTER.md","vote_bank.py","direction_bank.py","refs.py"]


def main():
    assert sha(R/"build/joint_v1.so")==state_for("R19")[1]["assets"][str(R/"build/joint_v1.so")]
    assert all((E/f).is_file() for f in CODE)
    paths=[path_for(tag,"out/orders.json") for tag in INPUTS]
    assert len(metadata(get(paths[-1])))==27
    base=["build/joint_v1.so","logs/vote-router-01.log",*(str(p.relative_to(R)) for p in paths)]
    for name,prev,part in (("R74s",None,"smoke"),("R74v","R74s","regression"),("R74","R74v",None)):
        opts={} if part else indexed()
        opts["cpu_parents"]=[*INPUTS,*opts.get("cpu_parents",[])]
        assets=base+([] if part else [opts["reuse_index"]["path"]])
        parents=["R01","R19",CONTROL[part or "A"]]+([prev] if prev else [])
        setup(name,parents,ALL if part else ARMS,decision=DOC,round_id="R74",
              samples=[part] if part else None,extension="vote_router",extra=CODE,assets=assets,
              cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500_000_000 if part else 2_000_000_000,check_arms=True,repeat_parent=prev,**opts)
    r,rq,v,vq=ARMS
    local=[(a,b) for a in ARMS for b in (PARENT,"r71_random","r71_cover","r71_identity","r71_direction",
                                         "r27_zero","r27_full1","r27_small10")]
    local.extend([(v,r),(vq,rq),(rq,r),(vq,v),(vq,r),(v,rq)])
    pairs=local+[(a,b) for a in ARMS for b in (P,M,"ag","A192","b6_p_bin")]
    paired("S74",["R01","G06","R19","R27","R71","R74"],DOC,pairs,
           {"vote_quota":[r,rq,v,vq]},amount=2_000_000_000)
    impact("S74",risk=True)
    write("D74h",one_side.config("S74","D74h",local,"L"))


if __name__=="__main__":main()

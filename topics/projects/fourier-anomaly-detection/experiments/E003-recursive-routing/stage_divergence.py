"""R83. Natural first decision by suffix rule for two different retrieval interventions."""
from pathlib import Path
import os

from configure import setup,indexed
from control import E,R,get,sha
from designs import P,M,write,paired
from study import path_for
from stage_b01 import impact
from stage_vote import CODE as VOTE_CODE
from stage_codes import CODE as CODED_CODE
from divergence_router import ARMS,ALL,MODES,INPUTS,PARENT,REFERENCES,CORNERS
from verify_run import state_for
import one_side

DOC="records/R83.md"
CODE=sorted(set([*VOTE_CODE,*CODED_CODE,"vote_router.py","code_router.py","stage_divergence.py",
    "divergence.py","divergence.cpp","divergence_verify.py","test_divergence.py","test_divergence_router.py",
    "DIVERGENCE.md"]))


def main():
    assert sha(R/"build/joint_v1.so")==state_for("R19")[1]["assets"][str(R/"build/joint_v1.so")]
    build=(R/"logs/divergence-build-01.log").read_text().splitlines()
    so=R/"build/divergence_v1.so"
    assert sha(so)=="2a4a59eef85a51297c11c40dbd88d3e8e23214b84c3b2dc5eecce1c0f4997b8c"
    for p in [Path(os.environ["E1"])/"bank/trajectory.cpp",Path(os.environ["E6"])/"extension/cross_routes.cpp",
              E/"divergence.cpp",E/"divergence.py",so]:
        assert str(p)+" "+sha(p) in build
    assert all((E/f).is_file() for f in CODE)
    paths=[path_for(tag,"out/orders.json") for tag in INPUTS]
    assert all(len(get(p))==27 for p in paths)
    base=["build/joint_v1.so",str(so.relative_to(R)),"logs/divergence-build-01.log",
          "logs/divergence-both-01.log",*(str(p.relative_to(R)) for p in paths)]
    for name,prev,part in (("R83s",None,"smoke"),("R83v","R83s","regression"),("R83","R83v",None)):
        opts={} if part else indexed()
        opts["cpu_parents"]=[*INPUTS,*opts.get("cpu_parents",[])]
        assets=base+([] if part else [opts["reuse_index"]["path"]])
        parents=["R01","R19","R74","R79"]+([prev] if prev else [])
        setup(name,parents,ALL if part else ARMS,decision=DOC,round_id="R83",
              samples=[part] if part else None,extension="divergence_router",extra=CODE,assets=assets,
              cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500_000_000 if part else 3_000_000_000,check_arms=True,repeat_parent=prev,**opts)
    local=[]
    facts={}
    for m in MODES:
        sf,fs=[f"r83_{m}_{c}" for c in CORNERS]
        ss=REFERENCES[m]
        local.extend([(sf,PARENT),(fs,PARENT),(ss,PARENT),(sf,ss),(fs,ss),(sf,fs)])
        facts["first_suffix_"+m]=[PARENT,sf,fs,ss]
    local.extend([(ARMS[0],ARMS[2]),(ARMS[1],ARMS[3])])
    pairs=local+[(a,b) for a in ARMS for b in (P,M,"ag","A192","b6_p_bin")]
    paired("S83",["R01","G06","R19","R74","R79","R83"],DOC,pairs,facts,amount=3_000_000_000)
    impact("S83",risk=True)
    write("D83h",one_side.config("S83","D83h",local,"L"))


if __name__=="__main__":main()

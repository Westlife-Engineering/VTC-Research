"""R33 stationary witness, updated rule and fixed-low comparisons."""
import one_side
import surplus_replay as g
import surplus_router as r
from configure import setup,indexed
from control import R,sha
from designs import paired,write,P,M
from stage_b01 import impact

DOC="records/R33.md"
CODE=["stage_surplus.py","surplus_router.py","surplus_replay.py","surplus.py","surplus.cpp","SURPLUS.md",
      "test_surplus.py","test_surplus_router.py","joint.py","joint.cpp","paired.py","study.py","arm_checks.py",
      "binary_inputs.py","switches.py","gate_replay.py","route_arms.py","reuse.py","test_joint_diagnostics.py"]


def design():
    pairs=[];facts={};side=[]
    for a in r.ARMS:
        pairs.extend((a,b) for b in ("ag","A192","uniform",r.D,"j12_joint",P,M))
        for key,b in g.HIGH.items():
            alias=a+"_"+key
            pairs.extend((alias,y) for y in (b,"d_"+key,a,P,M,"ag"))
            side.append((alias,b))
        pairs.append((a+"_j",a+"_ub"))
        facts[a+"_high_action"]=[g.HIGH["ub"],a+"_ub",g.HIGH["j"],a+"_j"]
    for suffix in ("","_j","_ub"):
        minus,plus,fm,fp,least=[a+suffix for a in r.ARMS]
        pairs.extend([(minus,plus),(minus,fm),(plus,fp),(fm,fp),(minus,least),(fm,least)])
        facts["sign_update"+suffix]=[fp,fm,plus,minus]
    return pairs,facts,side


def build():
    assert sha(R/"build/surplus_v1.so")=="b727b0f9c012d1f61d1b08eeb1c72fdae20a0442e3c6687bb96f106b12ad7f2c"
    base=["build/surplus_v1.so","logs/surplus-synth-01.log","logs/surplus-review-01.log","build/joint_v1.so"]
    for name,prev,group in (("R33s",None,"smoke"),("R33v","R33s","regression"),("R33","R33v",None)):
        ext={} if group else indexed()
        setup(name,["R01","R12"]+([prev] if prev else []),[r.CHECK,*r.ARMS] if group else r.ARMS,
              decision=DOC,round_id="R33",extension="surplus_router",samples=[group] if group else None,
              cache=not group,audit=bool(group),workers=6 if group=="smoke" else 8,check_arms=True,extra=CODE,
              amount=500000000 if group else 1800000000,repeat_parent=prev,
              assets=base+([] if group else [ext["reuse_index"]["path"]]),**ext)
    write("G33",dict(name="G33",parents=g.PARENTS,pred=g.PARENTS,program="surplus_replay.py",
          code=CODE+["frontend.py","minimal.py"],decision=DOC,kind="replay",samples=["A","calibration"],
          arms=list(g.ARMS),outputs=["summary.json","predictions.jsonl","audit.json"],reserve_bytes=1400000000))
    pairs,facts,side=design()
    paired("S33",["R01","R12","G06","R19","R33","G33"],DOC,pairs,facts)
    impact("S33",risk=True)
    write("D33h",one_side.config("S33","D33h",side,"L"))


if __name__=="__main__":build()

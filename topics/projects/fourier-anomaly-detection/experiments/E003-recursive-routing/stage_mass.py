"""Build the quality probes and their matched two-background interventions."""
from configure import setup,indexed
from control import R,sha
from designs import P,M,write,paired
from stage_b01 import impact
import mass_router as mr
import mass_replay as g

D="records/R25.md"
CODE=["stage_mass.py","mass.py","mass.cpp","MASS.md","mass_router.py","test_mass.py","test_mass_router.py",
      "mass_replay.py","binary_inputs.py","switches.py","gate_replay.py","paired.py",
      "study.py","arm_checks.py","route_arms.py","reuse.py"]


def build():
    assert sha(R/"build/mass_v1.so")=="be44000d52b2b1e95ea182dabaa5ed4bf0a85a7ac6fdb7dd0a9f711daa042be2"
    base=["build/mass_v1.so","logs/mass-synth-01.log","logs/mass-physical-01.log"]
    for name,prior,part in (("R25s",None,"smoke"),("R25v","R25s","regression"),("R25","R25v",None)):
        opts={} if part else indexed()
        setup(name,["R01","R12"]+([prior] if prior else []),[mr.CHECK,*mr.ARMS] if part else mr.ARMS,
              decision=D,round_id="R25",extension="mass_router",samples=[part] if part else None,
              cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              assets=base+([] if part else [opts["reuse_index"]["path"]]),extra=CODE,
              amount=500000000 if part else 1000000000,check_arms=True,repeat_parent=prior,**opts)
    parents=["G06","G15","R25"]
    write("G25",dict(name="G25",parents=parents,pred=parents,program="mass_replay.py",code=CODE+["frontend.py","minimal.py"],
          decision=D,kind="replay",samples=["A","calibration"],arms=list(g.ARMS),
          outputs=["summary.json","predictions.jsonl","audit.json"],reserve_bytes=900000000))
    pairs=[];facts={}
    for a in mr.ARMS:
        pairs.extend((a,c) for c in ("ag","fg",mr.D,"j12_joint","A192","uniform",P,M))
        for key,parent in g.HIGH.items():
            candidate=a+"_"+key
            pairs.extend((candidate,c) for c in (parent,"m15_p_d_"+key,a,P,M,"ag"))
        jb=a+"_j";ub=a+"_ub"
        pairs.append((jb,ub))
        facts[a+"_vs_d"]=["m15_p_d_ub",ub,"m15_p_d_j",jb]
        facts[a+"_vs_lf"]=[g.HIGH["ub"],ub,g.HIGH["j"],jb]
    for ending in ("","_j","_ub"):
        for other in ("r25_count","r25_frozen"):
            pairs.append(("r25_mass"+ending,other+ending))
    paired("S25",["R01","R12","G06","G15","R25","G25"],D,pairs,facts)
    impact("S25",risk=True)


if __name__=="__main__":
    build()

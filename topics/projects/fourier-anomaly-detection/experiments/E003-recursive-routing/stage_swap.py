"""R23 counterfactuals. All arms need their own real readout unless a full input already exists."""
import sys
from configure import setup,indexed
from control import R
from verify_run import state_for
from study import path_for
from designs import write,paired,P,M
from stage_b01 import impact
from swap_plan import PARENT,ARMS,CONTROL,SWAP,BIN,ROTATE,RANDOM

D="records/R23.md"
CODE=["swap_plan.py","stage_swap.py","test_swap_plan.py","swap_router.py"]
EXTRA=["arm_checks.py","swap_verify.py","tables.py","worker.py","study.py","reuse.py","paired.py"]


def plan():
    write("D23",dict(name="D23",program="swap_plan.py",kind="analysis",decision=D,parents=["G18"],
          pred=["G18"],samples=["A","calibration"],outputs=["summary.json","assignment.json"],
          code=CODE,reserve_bytes=60_000_000))


def physical():
    name="R23"
    path=path_for("D23","out/assignment.json");src=str(path.relative_to(R))
    assets=[src,str(path.parent.parent.relative_to(R)/"receipt.json"),
            str(path_for("D23","out/summary.json").relative_to(R)),"logs/R23-synth-01.log"]
    for suffix,part,prior in (("s","smoke",None),("v","regression","R23s"),("",None,"R23v")):
        ext={} if part else indexed()
        ext["cpu_parents"]=["D23",*ext.get("cpu_parents",[])]
        locked=assets+([] if part else [ext["reuse_index"]["path"]])
        setup(name+suffix,["R01","R19"]+([prior] if prior else []),[CONTROL,*ARMS] if part else ARMS,
              decision=D,round_id=name,extension="swap_router",extra=CODE+EXTRA,assets=locked,
              samples=[part] if part else None,cache=not part,audit=bool(part),
              workers=6 if part=="smoke" else 8,amount=500000000 if part else 1500000000,
              offline_only=True,assignment=src,check_arms=True,repeat_parent=prior,
              prompt_source=state_for("R01")[0].name,**ext)


def protocol():
    pairs=[(a,b) for a in ARMS for b in (PARENT,P,M,"ag","A192","uniform")]
    pairs.extend([(SWAP,ROTATE),(SWAP,RANDOM),(ROTATE,RANDOM),(BIN,SWAP),(BIN,ROTATE),(BIN,RANDOM)])
    paired("S23",["R01","R19","R23"],D,pairs)
    impact("S23",risk=True)
    write("L23",dict(name="L23",program="swap_verify.py",kind="analysis",decision=D,
          parents=["S23","D23","R19","R23"],pred=["R19","R23"],samples=["A","calibration"],
          outputs=["summary.json","blocks.csv"],reserve_bytes=30000000,
          code=CODE+EXTRA+["swap_blocks.py","test_swap_blocks.py","SWAP_BLOCKS.md","frontend.py",
                           "minimal.py","route_arms.py"]))


if __name__=="__main__":
    for name in sys.argv[1:]:
        {"D23":plan,"R23":physical,"S23":protocol}[name]()

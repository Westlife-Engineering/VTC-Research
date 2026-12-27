"""Freeze R14 actual small-library actions separately from later gate inference."""
import compact_action as act
from configure import setup,indexed
from study import R,path_for


def stage():
    parts=act.config()
    physical=path_for("D03","out/material.json")
    source=parts["assets"]+["logs/R14-actions-01.log",str(physical.relative_to(R)),
                            str((physical.parent.parent/"receipt.json").relative_to(R))]
    files=["arm_checks.py","study.py","refs.py","reuse.py","reduced.py","compact_verify.py",
           "stage_actions.py","test_compact_action.py","COMPACT_ACTION.md"]
    for suffix,sample,check in (("s","smoke",None),("v","regression","R14s"),("",None,"R14v")):
        original="R03"+suffix
        parents=["R01","R00a1",original]+([check] if check else [])
        extra={} if suffix else indexed()
        extra["cpu_parents"]=["D01","D03"]+extra.get("cpu_parents",[])
        assets=source+([extra["reuse_index"]["path"]] if not suffix else [])
        setup("R14"+suffix,parents,(act.CHECKS if suffix else [])+act.ARMS,
              decision="records/R14.md",round_id="R14",extension="compact_action",
              prior_identity=original,cache=not suffix,audit=bool(suffix),
              samples=[sample] if sample else None,extra=files,assets=assets,
              support_plan=parts,check_arms=True,workers=6 if sample=="smoke" else 8,
              amount=500000000 if suffix else 1500000000,**extra)


if __name__=="__main__":
    stage()

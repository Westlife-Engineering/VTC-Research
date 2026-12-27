"""R13. D13 signed support before all three GPU stages."""
from configure import setup,indexed
from designs import P,M,paired
from stage_b01 import impact
from study import R,path_for
import replica_bank as rb


def stage():
    decision="records/R13.md"
    support=rb.config()
    material=path_for("D13","out/material.json")
    data=support["assets"]+["logs/replica-map-01.log",str(material.relative_to(R)),
                            str((material.parent.parent/"receipt.json").relative_to(R))]
    files=["arm_checks.py","study.py","refs.py","reuse.py","reduced.py","replica_verify.py",
           "replica_support.py","stage_replica.py","test_replica_bank.py","REPLICA_BANK.md","test_reduced.py"]
    for suffix,sample,check in (("s","smoke",None),("v","regression","R13s"),("",None,"R13v")):
        original="R03"+suffix
        parents=["R01","R00a1",original]+([check] if check else [])
        extra={} if suffix else indexed()
        extra["cpu_parents"]=["D01","D03","D13"]+extra.get("cpu_parents",[])
        assets=data+([extra["reuse_index"]["path"]] if not suffix else [])
        setup("R13"+suffix,parents,(rb.CHECKS if suffix else [])+rb.ARMS,decision=decision,round_id="R13",
              extension="replica_bank",prior_identity=original,cache=not suffix,audit=bool(suffix),
              samples=[sample] if sample else None,extra=files,assets=assets,support_plan=support,check_arms=True,
              workers=6 if sample=="smoke" else 8,amount=500000000 if suffix else 1000000000,**extra)
    pairs=[]
    for a in rb.ARMS:
        _,orig=rb.SPECS[a]
        base="ag" if a.startswith("ag_") else M
        pairs.extend((a,b) for b in (base,orig,orig.replace("_random_","_cover_"),P,M))
        if "_16_" in a:
            pairs.extend([(a,a.replace("_16_","_8_")),(orig,orig.replace("_16","_8"))])
    paired("S13",["R01","R03","R13"],decision,pairs)
    impact("S13",risk=True)


if __name__=="__main__":
    stage()

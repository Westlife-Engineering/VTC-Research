"""R67. Give collective demand a vote in selecting the next representative."""
from control import E,R,sha
from configure import setup,indexed
from designs import paired,P,M
from stage_b01 import impact
from facility_router import ARMS,ALL

DOC="records/R67.md"
CODE=["stage_facility.py","facility.py","facility.cpp","test_facility.py","FACILITY.md","facility_verify.py",
      "test_facility_router.py","online_equivalence.py","arm_checks.py","study.py","paired.py","reuse.py",
      "partial_hold.py","test_partial_hold.py"]


def main():
    assert sha(R/"build/facility_v1.so")=="6c4ceb283297c603234cc734d543255e60a513b33c78a501e68b6518a114059b"
    assert sha(E/"facility.cpp")=="2977491c5bf8110b0d8b410466da7f712215259ea8aaa7b7acd107a0aa287536"
    for name,prior,part in (("R67s",None,"smoke"),("R67v","R67s","regression"),("R67","R67v",None)):
        opt={} if part else indexed()
        assets=["build/facility_v1.so","logs/facility-build-01.log","logs/facility-router-01.log"]
        if not part:assets.append(opt["reuse_index"]["path"])
        setup(name,["R01","R12"]+([prior] if prior else []),ALL if part else ARMS,
              decision=DOC,round_id="R67",samples=[part] if part else None,extension="facility_router",
              extra=CODE,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500000000 if part else 5000000000,check_arms=True,repeat_parent=prior,**opt)
    ra,sa,ru,su,fa,fu,fr=ARMS
    pairs=[(a,b) for a in ARMS for b in ("j12_joint","ag","A192",P,M,"b6_p_bin","r60_uen")]
    pairs.extend([(fa,fr),(fa,fu),(ra,sa),(ru,su),(ra,ru),(sa,su),(fa,ra),(fu,ru),(fa,sa)])
    paired("S67",["R01","G06","R12","G60","R67"],DOC,pairs,
           {"reverse_all_cap":[su,ru,sa,ra],"forward_cap":[ru,fu,ra,fa]},amount=2_500_000_000)
    impact("S67",risk=True)


if __name__=="__main__":main()

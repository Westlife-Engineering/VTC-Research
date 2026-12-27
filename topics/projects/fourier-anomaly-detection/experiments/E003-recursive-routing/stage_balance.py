"""R68. Centered residual balancing and signed by updating controls."""
from configure import setup,indexed
from designs import paired,P,M
from stage_b01 import impact
from balance import ARMS

DOC="records/R68.md"
CODE=["stage_balance.py","balance_verify.py","test_balance.py","BALANCE.md","arm_checks.py",
      "study.py","online_equivalence.py","paired.py","reuse.py","partial_hold.py","test_partial_hold.py"]


def main():
    for name,prior,part in (("R68s",None,"smoke"),("R68v","R68s","regression"),("R68","R68v",None)):
        opt={} if part else indexed()
        assets=["logs/balance-02.log"]
        if not part:assets.append(opt["reuse_index"]["path"])
        setup(name,["R01","R19","R27"]+([prior] if prior else []),ARMS,
              decision=DOC,round_id="R68",samples=[part] if part else None,extension="balance",
              extra=CODE,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500_000_000 if part else 2_500_000_000,check_arms=True,repeat_parent=prior,**opt)
    s,a,sf,af,x,t=ARMS
    pairs=[(u,b) for u in ARMS for b in ("j12_joint","ag","A192",P,M,"b6_p_bin","r60_uen","c18_p_j")]
    pairs.extend([(s,sf),(s,a),(s,af),(a,af),(sf,af),(s,x),(s,t),(t,x)])
    paired("S68",["R01","G06","R12","R19","G60","R68"],DOC,pairs,
           {"signed_update":[af,sf,a,s]},amount=2_500_000_000)
    impact("S68",risk=True)


if __name__=="__main__":main()

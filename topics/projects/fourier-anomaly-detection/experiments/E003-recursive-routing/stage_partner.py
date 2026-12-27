"""Physical second-stage partner exclusion, derived after D29a using the U20 device suffix."""
from configure import setup
from control import E,R,get
import partner_router as live


def build():
    orig=get(E/"configs/U20.json")
    assert orig["extension"]=="two_cell_router" and "u20_device" in orig["arms"]
    plan=live.pr.config()
    assert plan==orig["support_plan"]
    assets=plan["assets"]+["logs/partner-bound-02.log","logs/u31-path-01.log","logs/u31-review-01.log"]
    code=orig["code"]+["configs/U20.json","records/U20.md","partner_bound.py","test_partner_bound.py",
                       "test_partner_router.py","partner_verify.py","test_partner_verify.py","stage_partner.py",
                       "records/D29.md","records/D29a.md","partner_study.py"]
    assert all((E/name).is_file() for name in code)
    assert all((R/name).is_file() for name in assets)
    for tag,prev,part in (("U31s",None,"smoke"),("U31v","U31s","regression"),("U31","U31v",None)):
        parents=["R01","R00a1","Q09","U20"]+([prev] if prev else [])
        setup(tag,parents,live.ARMS,decision="records/U31.md",round_id="U31",extension="partner_router",
              extra=code,assets=assets,cpu_parents=orig["cpu_parents"]+["D29a"],support_plan=plan,
              check_arms=True,audit=bool(part),samples=[part] if part else None,
              amount=500000000 if part else 1500000000,workers=6 if part=="smoke" else 8)


if __name__=="__main__":build()

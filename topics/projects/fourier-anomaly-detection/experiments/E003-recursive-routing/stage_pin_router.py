"""R88. Validate physical sparse lookup vs saved full-row maxima."""
from control import E, R, get
from configure import setup
from study import path_for
from pin_router import ARMS
from pin_verify import metadata


def main():
    products = metadata(get(R/"bank/certified.json")["products"])
    assert len(products) == 27 and sum(p["n"] for p in products.values()) == 844
    assets = ["logs/pin-router-01.log", str(path_for("G84","out/fits.json").relative_to(R))]
    code = [*get(E/"configs/G84.json")["code"], "pin_gate.py", "pin_verify.py", "test_pin_router.py",
            "PIN_ROUTER.md", "online_equivalence.py", "map_store.py", "arm_checks.py", "study.py",
            "route_arms.py", "stage_pin_router.py", "partial_hold.py", "test_partial_hold.py"]
    for name,prior,part in (("R88s",None,"smoke"),("R88v","R88s","regression"),("R88","R88v",None)):
        setup(name, ["R01","R00a1","Q09"]+([prior] if prior else []), ARMS,
              decision="records/R88.md", round_id="R88", samples=[part] if part else None,
              extension="pin_router", extra=code, assets=assets, cache=False, audit=bool(part),
              workers=6 if part=="smoke" else 8, amount=500_000_000 if part else 2_000_000_000,
              check_arms=True, repeat_parent=prior, cpu_parents=["D09","G64","G84"])


if __name__=="__main__":
    main()

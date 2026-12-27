"""R69. Real host tensors, one threshold, two predeclared dispersion rules."""
from control import E,R,get,sha
from configure import setup
from simple_medoid import ARMS
from simple_medoid_verify import metadata
from study import path_for


def main():
    book=path_for("D22","out/summary.json")
    products=get(book)["products"]
    assert len(products)==27 and sum(x["n"] for x in products.values())==844
    fits=path_for("G66","out/fits.json")
    expected=metadata(products)
    assert len(expected)==27 and {m["fits_sha"] for m in expected.values()}=={sha(fits)}
    paths=[book,fits,*(path_for("D22",f"out/{k}.npy") for k in sorted(products))]
    assets=["logs/simple-medoid-01.log",*[str(p.relative_to(R)) for p in paths]]
    code=[*get(E/"configs/R39.json")["code"],"affine_gate.py","simple_medoid_verify.py",
          "test_simple_medoid.py","SIMPLE_MEDOID.md","stage_simple_medoid.py",
          "partial_hold.py","test_partial_hold.py"]
    for name,prior,part in (("R69s",None,"smoke"),("R69v","R69s","regression"),("R69","R69v",None)):
        setup(name,["R01","R00a1","R19","R39"]+([prior] if prior else []),ARMS,
              decision="records/R69.md",round_id="R69",samples=[part] if part else None,extension="simple_medoid",
              extra=code,assets=assets,cache=False,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500_000_000 if part else 1_600_000_000,check_arms=True,repeat_parent=prior,
              cpu_parents=["D22","G66"])


if __name__=="__main__":main()

"""R91. Exact compact LM input replay for the raw logits diagnostic."""
from configure import setup
from control import R, E, get, sha
from study import path_for
from verify_run import state_for


def main():
    index=path_for("D91","out/index.json")
    src=path_for("D91","out/inputs.jsonl")
    summary=get(path_for("D91","out/summary.json"))
    assert sha(index)==summary["index_sha"] and sha(src)==summary["sha256"]
    original=state_for("R01")[0].name
    assert summary["source_run"]==original
    code=["worker.py","study.py","reuse.py","raw_logits.py","raw_verify.py","exact_inputs.py","test_exact_inputs.py",
          "test_raw_logits.py","stage_raw.py","partial_hold.py","test_partial_hold.py","EXACT_INPUTS.md"]
    assert all((E/x).is_file() for x in code)
    assets=["logs/raw-logits-01.log",str(index.relative_to(R)),str(src.relative_to(R))]
    for name,prior,part in (("R91s",None,"smoke"),("R91v","R91s","regression"),("R91","R91v",None)):
        setup(name,["R01"]+([prior] if prior else []),summary["arms"],decision="records/R91.md",round_id="R91",
              samples=[part] if part else None,stage="readout_audit",extra=code,assets=assets,
              workers=6 if part=="smoke" else 8,amount=500_000_000 if part else 1_500_000_000,
              prompt_source=original,repeat_parent=prior,input_index=str(index.relative_to(R)),
              index_sha=summary["index_sha"],cpu_parents=["D91"],audit=bool(part))


if __name__=="__main__":
    main()

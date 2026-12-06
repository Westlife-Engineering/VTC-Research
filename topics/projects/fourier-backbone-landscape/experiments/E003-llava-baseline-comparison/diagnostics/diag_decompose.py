"""ScienceQA-IMG under the protocol variants of the supplementary runs, all on the same 2,017 questions (CPU only).

Usage: diag_decompose.py            -> writes records/scienceqa-protocol-variants.json and prints the tables

Variants (padding / centre crop; native / official question text for the 32 whitespace questions;
SDPA / eager attention). Every variant is assembled from accepted runs: a run's own documents carry its
answers, a square image carries the answer of the square-image run when the variant needs that attention,
and the archive otherwise. The reference is the archived Vanilla padding run (SDPA, native text).
"""

import json
import sys
import time
from pathlib import Path

import diag_common as common
import diag_accept_scienceqa as sqa

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "audit"))
import common as audit  # noqa: E402

N = 2017
HISTORICAL = 66.8
RUNS = common.RUNS


def one(unit, name="acceptance.json"):
    found = sorted(p for p in (RUNS / unit).glob("formal-*/") if (p / name).exists() and "-pre-" not in p.name)
    if not found:
        return None
    return found[-1]


def paired(unit):
    path = one(unit, "paired.jsonl")
    return None if path is None else {r["doc_id"]: r for r in common.lines(path / "paired.jsonl")}


def rows(unit):
    path = one(unit)
    return None if path is None else json.loads((path / "acceptance.json").read_text())["rows"]


def main():
    control = audit.Run(sqa.TASK, json.loads((sqa.CONTROL / "done.json").read_text()))
    if len(control.samples) != N:
        raise ValueError("The archived Vanilla run does not cover the 2,017 questions")
    record = json.loads((common.RECORDS / "scienceqa-prep.json").read_text())
    shape = [record["documents"][i]["shape"] for i in range(N)]
    square = [i for i in range(N) if shape[i] == "square"]
    run = [i for _, i in record["run_ids"]]
    whitespace = [r["doc_id"] for r in record["whitespace"]["rows"]]
    crop, recheck = paired("diag-scienceqa-vanilla-crop"), paired("diag-scienceqa-vanilla-crop-recheck")
    pad_sdpa, pad_eager = paired("diag-scienceqa-vanilla-pad"), paired("diag-scienceqa-vanilla-pad-eager")
    crop_eager = paired("diag-scienceqa-vanilla-crop-eager")
    square_eager, official, official_eager = rows("diag-scienceqa-square-eager"), rows("diag-scienceqa-official"), rows("diag-scienceqa-official-eager")
    base = {i: bool(control.samples[i]["exact_match"]) for i in range(N)}
    variants = {"padding · SDPA": dict(base)}
    if crop:
        variants["crop · SDPA"] = {**base, **{i: bool(crop[i]["crop"]) for i in run}}
    if recheck:
        variants["crop · SDPA · recheck"] = {**base, **{i: bool(recheck[i]["crop"]) for i in run}}
    if official:
        variants["crop · SDPA · official text"] = {**variants["crop · SDPA"], **{
            r["doc_id"]: r["crop_official"]["task_correct"] for r in official}}
    if pad_eager and square_eager:
        variants["padding · eager"] = {**base, **{i: bool(pad_eager[i]["crop"]) for i in run},
                                       **{r["doc_id"]: r["correct"] for r in square_eager}}
    if crop_eager and square_eager:
        variants["crop · eager"] = {**base, **{i: bool(crop_eager[i]["crop"]) for i in run},
                                    **{r["doc_id"]: r["correct"] for r in square_eager}}
        if official_eager:
            variants["crop · eager · official text"] = {**variants["crop · eager"], **{
                r["doc_id"]: r["crop_official"]["task_correct"] for r in official_eager}}
    if len(run) + len(square) != N or any(i in square for _, i in record["run_ids"]):
        raise ValueError("Run documents and square documents do not partition the 2,017 questions")

    def summary(values, reference):
        n = len(values)
        return dict(correct=sum(values.values()), accuracy=100 * sum(values.values()) / n,
                    minus_historical_pp=100 * sum(values.values()) / n - HISTORICAL,
                    wrong_to_right=sum(not reference[i] and values[i] for i in values),
                    right_to_wrong=sum(reference[i] and not values[i] for i in values),
                    by_shape={s: dict(questions=sum(shape[i] == s for i in values),
                                      correct=sum(values[i] for i in values if shape[i] == s)) for s in common.STRATA})

    out = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), questions=N, historical=HISTORICAL,
               vs_padding_sdpa={name: summary(v, base) for name, v in variants.items()},
               crop_effect=dict(
                   sdpa=summary(variants["crop · SDPA"], variants["padding · SDPA"]) if "crop · SDPA" in variants else None,
                   eager=summary(variants["crop · eager"], variants["padding · eager"]) if "crop · eager" in variants else None),
               attention_effect=dict(
                   padding=summary(variants["padding · eager"], variants["padding · SDPA"]) if "padding · eager" in variants else None,
                   crop=summary(variants["crop · eager"], variants["crop · SDPA"]) if "crop · eager" in variants else None),
               official_text_effect=dict(
                   sdpa=summary(variants["crop · SDPA · official text"], variants["crop · SDPA"]) if "crop · SDPA · official text" in variants else None,
                   eager=summary(variants["crop · eager · official text"], variants["crop · eager"]) if "crop · eager · official text" in variants else None),
               identity=dict(
                   padding_sdpa=dict(documents=len(run), same=sum(pad_sdpa[i]["same_as_archive"] for i in run)) if pad_sdpa else None,
                   crop_sdpa_recheck=dict(documents=len(run), same_answer=sum(recheck[i]["crop_text"] == crop[i]["crop_text"] for i in run),
                                          changed=[dict(doc_id=i, first_round=crop[i]["crop_text"], rerun=recheck[i]["crop_text"],
                                                        first_round_correct=crop[i]["crop"], rerun_correct=recheck[i]["crop"])
                                                   for i in run if recheck[i]["crop_text"] != crop[i]["crop_text"]])
                   if recheck and crop else None,
                   padding_eager=dict(documents=len(run), same=sum(pad_eager[i]["same_as_archive"] for i in run)) if pad_eager else None,
                   crop_eager_vs_crop_sdpa=dict(documents=len(run), same_answer=sum(
                       crop_eager[i]["crop_text"] == crop[i]["crop_text"] for i in run)) if crop_eager and crop else None,
                   square_eager=dict(questions=len(square_eager), same=sum(r["text"] == r["archived"]["text"] for r in square_eager)) if square_eager else None,
                   official_sdpa=dict(questions=len(official), pad_same=sum(r["pad_official"]["text"] == r["archive_pad_native"]["text"] for r in official),
                                      crop_same=sum(r["crop_official"]["text"] == r["accepted_crop_native"]["text"] for r in official)) if official else None,
                   official_eager=dict(questions=len(official_eager), pad_same_native_archive=sum(r["pad_official"]["text"] == r["archive_pad_native"]["text"] for r in official_eager),
                                       crop_same_native_archive=sum(r["crop_official"]["text"] == r["accepted_crop_native"]["text"] for r in official_eager)) if official_eager else None),
               whitespace_questions=dict(
                   count=len(whitespace),
                   padding_sdpa=sum(base[i] for i in whitespace),
                   crop_sdpa=sum(variants["crop · SDPA"][i] for i in whitespace) if "crop · SDPA" in variants else None,
                   crop_sdpa_official=sum(variants["crop · SDPA · official text"][i] for i in whitespace) if "crop · SDPA · official text" in variants else None,
                   padding_eager=sum(variants["padding · eager"][i] for i in whitespace) if "padding · eager" in variants else None,
                   crop_eager=sum(variants["crop · eager"][i] for i in whitespace) if "crop · eager" in variants else None,
                   crop_eager_official=sum(variants["crop · eager · official text"][i] for i in whitespace) if "crop · eager · official text" in variants else None))
    (common.RECORDS / "scienceqa-protocol-variants.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    for name, v in out["vs_padding_sdpa"].items():
        print(f"{name:32s} {v['correct']:5d}  {v['accuracy']:.4f}%  vs 66.8 {v['minus_historical_pp']:+.2f}  "
              f"vs padding/SDPA {v['wrong_to_right']}/{v['right_to_wrong']}  by shape "
              f"{ {s: (b['correct'], b['questions']) for s, b in v['by_shape'].items()} }")
    for key in ("crop_effect", "attention_effect", "official_text_effect"):
        print(key, {k: (v["correct"], round(v["accuracy"], 4), v["wrong_to_right"], v["right_to_wrong"]) if v else None
                    for k, v in out[key].items()})
    print("identity", json.dumps(out["identity"], ensure_ascii=False))
    print("whitespace", out["whitespace_questions"])


if __name__ == "__main__":
    main()

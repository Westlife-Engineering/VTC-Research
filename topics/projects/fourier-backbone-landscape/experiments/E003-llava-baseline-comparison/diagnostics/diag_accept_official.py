"""Acceptance of the whitespace-difference ScienceQA questions on the official 2023 text (CPU only).

Usage: diag_accept_official.py <attempt>

Every question is generated twice with the text the 2023-10-11 LLaVA evaluation built
(``llava/eval/model_vqa_science.py`` at ce1aa08d129bd7df931a7067bcb79cf3cb3a1af5): ``continuous`` is the
padding path of this round and ``crop`` the 2023 centre-crop path, both on that text. The checks cover
pairing, the inputs against the plan, RoPE positions and KV write indices. Each answer is scored with
the task's scorer and with the official parser (``llava/eval/eval_science_qa.py`` at the same commit).
"""

import json
import re
import sys
from pathlib import Path

import diag_common as common
from diag_accept_scienceqa import CONTROL, EXP, LAYERS, TASK, audit, load, position_problems

INPUTS = common.INPUTS / "scienceqa-official"
OPTIONS = ["A", "B", "C", "D", "E"]
ACCEPTED_CROP = common.RUNS / "diag-scienceqa-vanilla-crop/formal-1796542868294952767"
sys.path.insert(0, str(EXP / "audit"))


def official(text, n_choices):
    """eval_science_qa.py@ce1aa08d lines 62-76: the parsed letter and its index among the choices (-1 = none)."""
    if text in OPTIONS:
        answer = text
    elif len(text) >= 3 and text[0] in OPTIONS and text[1:3] == ". ":
        answer = text[0]
    else:
        found = re.findall(r"The answer is ([A-Z]).", text)
        answer = found[0] if len(found) == 1 else "FAILED"
    return dict(parsed=answer, index=OPTIONS.index(answer) if answer in OPTIONS[:n_choices] else -1)


def count_choices(prompt):
    """Number of option lines of a question text."""
    return len(re.findall(r"^([A-E])\. ", prompt, re.M))


def inputs_problems(row, name, expect, want_pixels, i):
    out = []
    if row["inputs"]["pixels"] != want_pixels:
        out.append(f"question {i}: the {name} tensor is not the verified one")
    for field, want in expect.items():
        if field in ("crop_pixels", "pixels"):
            continue
        got = row["inputs"][field]
        if field == "size":
            got = list(got)
        if got != want:
            out.append(f"question {i}: {name} {field} differs from the plan")
    return out


def check(path):
    path = Path(path)
    a = load(path)
    formal = json.loads((INPUTS / "plan.json").read_text())
    record = json.loads((common.RECORDS / "scienceqa-prep.json").read_text())
    official_rows = {r["doc_id"]: r for r in record["whitespace"]["rows"]}
    control = audit.Run(TASK, json.loads((CONTROL / "done.json").read_text()))
    accepted = {r["doc_id"]: r for r in common.lines(ACCEPTED_CROP / "paired.jsonl")}
    eager = "eager" in a["done"]["mode"].split("+")
    attention = "eager" if eager else "sdpa"
    problems, rows, planned = [], {}, {}
    keys = list(a["plan"]["docs"])[:a["done"]["limit"]] if a["done"]["limit"] else list(a["plan"]["docs"])
    for key in keys:
        pd = a["plan"]["docs"][key]
        base = formal["docs"].get(key)
        if base is None or any(pd[f] != base[f] for f in ("doc", "expect", "official")):
            problems.append(f"{path.name}: document {key} does not match the frozen question")
            continue
        i = pd["doc"]
        if official_rows[i]["official"] != pd["official"]:
            raise ValueError(f"Question {i} of the plan is not the recorded whitespace question")
        planned[int(key)] = (pd, i)
    for row in a["trace"]:
        if (row["subset_doc"] not in planned or row["pass_name"] not in ("crop", "continuous")
                or (row["pass_name"] == "crop" and row.get("crop_mode") is None)
                or row.get("attention", "sdpa") != attention):
            problems.append(f"{path.name}: unexpected trace row for document {row['subset_doc']} "
                            f"(pass {row['pass_name']}, attention {row.get('attention')})")
            continue
        slot = (row["pass_name"], row["subset_doc"])
        if slot in rows:
            problems.append(f"{path.name}: duplicate {slot[0]} record for question {row['subset_doc']}")
        rows[slot] = row
    missing = [k for k in planned if ("crop", k) not in rows or ("continuous", k) not in rows]
    if missing:
        problems.append(f"{path.name}: no crop and padding row for questions {missing[:8]}")
    if a["done"]["state"] == "passed" and (sorted(a["samples"]) != sorted(planned) or a["results"] is None):
        problems.append(f"{path.name}: samples or lmms results do not match the plan")
    elif (a["done"]["state"] == "passed"
          and a["results"]["n-samples"][a["plan"]["task"]]["effective"] != len(planned)):
        problems.append(f"{path.name}: lmms-eval did not score every planned question")

    out = []
    for key, (pd, i) in planned.items():
        expect = pd["expect"]
        sample = a["samples"].get(int(key))
        native = official_rows[i]["native"]
        if control.samples[i]["input"] != native:
            raise ValueError(f"The archived prompt of question {i} is not the native text")
        n_choices = count_choices(native)
        target = control.samples[i]["target"]
        if n_choices < 2 or OPTIONS[:n_choices][-1] < target or count_choices(pd["official"]) != n_choices:
            raise ValueError(f"Unexpected option list for question {i}")
        if sample is not None and (sample["input"] != pd["official"] or sample["target"] != target):
            raise ValueError(f"The logged prompt of question {i} is not the official text with the native truth")
        entry = dict(
            question=key, doc_id=i, official_id=official_rows[i]["official_id"], shape=record["documents"][i]["shape"],
            n_choices=n_choices, target=target,
            archive_pad_native=dict(text=common.answer(control.samples[i]),
                                    correct=bool(control.samples[i]["exact_match"])),
            accepted_crop_native=dict(text=accepted[i]["crop_text"], correct=bool(accepted[i]["crop"])))
        for name, field, want_pixels in (("continuous", "pad_official", expect["pixels"]),
                                         ("crop", "crop_official", expect["crop_pixels"])):
            row = rows.get((name, key))
            if row is None:
                continue
            problems += inputs_problems(row, name, expect, want_pixels, i)
            problems += position_problems(row, f"{i}/{name}")
            if len(row["output_tokens"]) >= expect["max_new_tokens"]:
                problems.append(f"question {i}: {name} hit the {expect['max_new_tokens']}-token limit")
            text = row["raw_text"]
            score = audit.rescore(TASK, i, text)
            if sample is not None and name == "crop" and (common.answer(sample) != text or score != sample["exact_match"]):
                problems.append(f"question {i}: the logged sample differs from the raw crop answer")
            entry[field] = dict(text=text, task_correct=bool(score),
                                official=official(text, n_choices),
                                official_correct=bool(official(text, n_choices)["index"] == OPTIONS.index(target)),
                                generated=len(row["output_tokens"]))
        if "pad_official" in entry and "crop_official" in entry:
            first, second = rows["continuous", key]["inputs"], rows["crop", key]["inputs"]
            if {k: v for k, v in first.items() if k != "pixels"} != {k: v for k, v in second.items() if k != "pixels"}:
                problems.append(f"question {i}: the two passes differ in more than the pixels")
        out.append(entry)

    def tally(select):
        chosen = [e for e in out if select(e)]
        n = len(chosen)
        return dict(questions=n, archive_pad_native=sum(e["archive_pad_native"]["correct"] for e in chosen),
                    pad_official_task=sum(e["pad_official"]["task_correct"] for e in chosen if "pad_official" in e),
                    crop_official_task=sum(e["crop_official"]["task_correct"] for e in chosen if "crop_official" in e),
                    pad_official_parser=sum(e["pad_official"]["official_correct"] for e in chosen if "pad_official" in e),
                    crop_official_parser=sum(e["crop_official"]["official_correct"] for e in chosen if "crop_official" in e),
                    accepted_crop_native=sum(e["accepted_crop_native"]["correct"] for e in chosen))

    complete = len(out) == len(formal["docs"]) and all("pad_official" in e and "crop_official" in e for e in out)
    report = dict(
        formal=not a["done"]["limit"], path=str(path), mode=a["done"]["mode"], attention=attention,
        questions=len(out), complete=complete, problems=problems,
        attempts=[dict(path=str(a["path"]), state=a["done"]["state"], cards=a["done"]["cards"], uuids=a["done"]["uuids"],
                       split=a["done"]["split"], gpu_seconds=a["done"]["gpu_seconds"], wall_seconds=a["done"]["wall_seconds"],
                       cotenancy=a["done"]["cotenancy"], foreign_at_launch=a["done"]["foreign_at_launch"],
                       plan=a["done"]["plan"], plan_sha256=a["done"]["plan_sha256"], limit=a["done"]["limit"],
                       code=a["done"]["code"], planned_questions=len(a["plan"]["docs"]), trace_rows=len(a["trace"]))],
        parser_disagreements=sum(e[f]["task_correct"] != e[f]["official_correct"] for e in out
                                 for f in ("pad_official", "crop_official") if f in e),
        overall=tally(lambda e: True) if complete else None,
        by_shape={s: tally(lambda e, s=s: e["shape"] == s) for s in common.STRATA},
        rows=out)
    (path / "acceptance.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("questions", "complete", "mode", "attention", "parser_disagreements")},
                     indent=1))
    print(f"problems: {len(problems)}")
    for line in problems[:20]:
        print("  ", line)
    return report


def verify(path):
    """Gate for the launcher."""
    report = check(path)
    return dict(problems=report["problems"], questions=report["questions"])


def main(argv):
    if len(argv) != 1:
        raise SystemExit(__doc__)
    report = check(argv[0])
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

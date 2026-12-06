"""Acceptance of a run on the square-image ScienceQA questions (CPU only).

Usage: diag_accept_square.py <attempt>

Every question is generated once, on the padding path (``continuous`` pass; for a square image it is
the tensor the 2023 crop path feeds as well). The checks cover pairing, the inputs against the plan,
RoPE positions and KV write indices; each answer is scored with the task's scorer and compared with the
archived Vanilla answer of the same question.
"""

import json
import sys
from pathlib import Path

import diag_common as common
from diag_accept_official import count_choices, inputs_problems, official
from diag_accept_scienceqa import CONTROL, EXP, TASK, audit, load, position_problems

INPUTS = common.INPUTS / "scienceqa-square"
OPTIONS = ["A", "B", "C", "D", "E"]
sys.path.insert(0, str(EXP / "audit"))


def check(path):
    path = Path(path)
    a = load(path)
    formal = json.loads((INPUTS / "plan.json").read_text())
    control = audit.Run(TASK, json.loads((CONTROL / "done.json").read_text()))
    eager = "eager" in a["done"]["mode"].split("+")
    attention = "eager" if eager else "sdpa"
    problems, rows, planned = [], {}, {}
    keys = list(a["plan"]["docs"])[:a["done"]["limit"]] if a["done"]["limit"] else list(a["plan"]["docs"])
    for key in keys:
        pd = a["plan"]["docs"][key]
        base = formal["docs"].get(key)
        if base is None or any(pd[f] != base[f] for f in ("doc", "expect")) or a["done"]["mode"].split("+")[0] != "control":
            problems.append(f"{path.name}: document {key} does not match the frozen square question")
            continue
        planned[int(key)] = pd
    for row in a["trace"]:
        if (row["subset_doc"] not in planned or row["pass_name"] != "continuous"
                or row.get("attention", "sdpa") != attention):
            problems.append(f"{path.name}: unexpected trace row for document {row['subset_doc']} "
                            f"(pass {row['pass_name']}, attention {row.get('attention')})")
            continue
        if ("continuous", row["subset_doc"]) in rows:
            problems.append(f"{path.name}: duplicate record for question {row['subset_doc']}")
        rows["continuous", row["subset_doc"]] = row
    missing = [k for k in planned if ("continuous", k) not in rows]
    if missing:
        problems.append(f"{path.name}: no padding row for questions {missing[:8]}")
    if a["done"]["state"] == "passed" and (sorted(a["samples"]) != sorted(planned) or a["results"] is None):
        problems.append(f"{path.name}: samples or lmms results do not match the plan")
    elif (a["done"]["state"] == "passed"
          and a["results"]["n-samples"][a["plan"]["task"]]["effective"] != len(planned)):
        problems.append(f"{path.name}: lmms-eval did not score every planned question")
    out = []
    for key, pd in planned.items():
        i, expect = pd["doc"], pd["expect"]
        row = rows.get(("continuous", key))
        if row is None:
            continue
        sample = a["samples"].get(int(key))
        if sample is not None and (sample["input"] != control.samples[i]["input"] or sample["target"] != control.samples[i]["target"]):
            raise ValueError(f"The logged prompt of question {i} is not the native text with the archived truth")
        problems += inputs_problems(row, "continuous", expect, expect["pixels"], i)
        problems += position_problems(row, f"{i}/continuous")
        if len(row["output_tokens"]) >= expect["max_new_tokens"]:
            problems.append(f"question {i}: the answer hit the {expect['max_new_tokens']}-token limit")
        text = row["raw_text"]
        score = audit.rescore(TASK, i, text)
        if sample is not None and (common.answer(sample) != text or score != sample["exact_match"]):
            problems.append(f"question {i}: the logged sample differs from the raw answer")
        n_choices = count_choices(control.samples[i]["input"])
        target = control.samples[i]["target"]
        out.append(dict(question=key, doc_id=i, target=target, text=text, correct=bool(score),
                        official=official(text, n_choices),
                        official_correct=bool(official(text, n_choices)["index"] == OPTIONS.index(target)),
                        archived=dict(text=common.answer(control.samples[i]), correct=bool(control.samples[i]["exact_match"])),
                        generated=len(row["output_tokens"])))
    same = [e for e in out if e["text"] == e["archived"]["text"]]
    complete = len(out) == len(formal["docs"])
    report = dict(
        formal=not a["done"]["limit"], path=str(path), mode=a["done"]["mode"], attention=attention,
        questions=len(out), complete=complete, problems=problems,
        same_answer_as_archive=len(same),
        changed=[dict(doc_id=e["doc_id"], archived=e["archived"]["text"], rerun=e["text"]) for e in out if e not in same],
        correct=sum(e["correct"] for e in out), official_correct=sum(e["official_correct"] for e in out),
        archived_correct=sum(e["archived"]["correct"] for e in out),
        attempts=[dict(path=str(a["path"]), state=a["done"]["state"], cards=a["done"]["cards"], uuids=a["done"]["uuids"],
                       split=a["done"]["split"], gpu_seconds=a["done"]["gpu_seconds"], wall_seconds=a["done"]["wall_seconds"],
                       cotenancy=a["done"]["cotenancy"], foreign_at_launch=a["done"]["foreign_at_launch"],
                       plan=a["done"]["plan"], plan_sha256=a["done"]["plan_sha256"], limit=a["done"]["limit"],
                       code=a["done"]["code"], planned_questions=len(a["plan"]["docs"]), trace_rows=len(a["trace"]))],
        rows=out)
    (path / "acceptance.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("questions", "complete", "mode", "attention", "same_answer_as_archive",
                                             "correct", "official_correct", "archived_correct")}, indent=1))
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

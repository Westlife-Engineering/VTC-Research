"""Answer parsing, label-only scoring and same-question transitions. No model access.

Binary answers have three readings fixed before the main table ran (RUNBOOK, convention 3): the plan's
strict rule, the same rule with one trailing full stop allowed, and the first generated token.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from .config import NO, YES

NONE = "no-visible-defect"
SURFACE = frozenset({"AK", "CH", "HS", "YW", "ZW"})
STRUCTURAL = frozenset({"BX", "PS", "QS"})
STATES = ("none", "correct", "other", "invalid")
BINARY_STATES = ("correct", "wrong", "invalid")
FLIPS = ("rescued", "lost", "both-correct", "both-wrong")
READINGS = ("strict", "period", "first-token")


def parse(kind: str, raw: str, letters=()) -> str | None:
    """Plan rule. Binary: only case-insensitive Yes/No. Choice: one capital letter inside the menu. Anything else is None."""
    text = raw.strip()
    if kind == "binary":
        low = text.casefold()
        return "Yes" if low == "yes" else "No" if low == "no" else None
    return text if len(text) == 1 and text in letters else None


def binary_reading(answer: dict, reading: str) -> str | None:
    """Binary reading of one answer record under one of the pre-registered rules."""
    if reading == "strict":
        return parse("binary", answer["text"])
    if reading == "period":
        return parse("binary", answer["text"].rstrip("."))
    if reading == "first-token":
        return {YES: "Yes", NO: "No"}.get(answer["first_token"])
    raise ValueError(f"unknown binary reading {reading}")


def outcome(question: dict, answer: dict, reading: str = "strict") -> dict:
    """One reading of one question. Invalid generations count as wrong, never as a missing record."""
    kind = question["kind"]
    parsed = (binary_reading(answer, reading) if kind == "binary"
              else parse(kind, answer["text"], tuple(question["options"])))
    valid = parsed is not None
    truth = question["truth_letter"]
    correct = valid and parsed == truth
    if not valid:
        state = "invalid"
    elif kind == "binary":
        state = "correct" if correct else "wrong"
    elif question["menu"][parsed] == NONE:
        state = "none"
    else:
        state = "correct" if correct else "other"
    yes = valid and kind == "binary" and parsed == "Yes"
    no = valid and kind == "binary" and parsed == "No"
    return dict(parsed=parsed, valid=valid, correct=correct, state=state,
                false_alarm=question["role"] == "normal" and yes, miss=question["role"] == "visible" and no)


def flatten(records: list[dict], questions: dict[str, dict], reading: str = "strict") -> list[dict]:
    """One flat row per answer record, joined with its question and item facts. Records without an answer are skipped."""
    rows = []
    for record in records:
        if "answer" not in record or record["answer"] is None or "text" not in record["answer"]:
            continue
        question = questions[record["question_id"]]
        row = {key: question[key] for key in ("question_id", "view_id", "pair_id", "product", "camera", "role",
                                              "kind", "small_batch", "truth_letter", "defect_code", "tiny")}
        row.update(truth=row.pop("truth_letter"), arm=record["arm"], variant=record.get("variant", "base"),
                   test=record.get("test", "main"), setting=record.get("setting"))
        row.update(outcome(question, record["answer"], reading))
        rows.append(row)
    return rows


def _key(row: dict, by: tuple[str, ...]) -> tuple:
    return tuple(row[k] for k in by)


def majority(rows: list[dict]) -> dict:
    """Most frequent truth of the group and its share: the class-prior baseline every arm is compared with."""
    counts = Counter(row["truth"] for row in rows)
    letter, n = counts.most_common(1)[0]
    return dict(majority_letter=letter, majority=round(n / len(rows), 4))


def table(rows: list[dict], arms: list[str], by=("role", "kind"), variant="base") -> list[dict]:
    """Denominators, errors and state counts per arm for every group with records, with the group's majority baseline."""
    groups = defaultdict(list)
    for row in rows:
        if row["variant"] == variant:
            groups[row["arm"], _key(row, by)].append(row)
    out = []
    for arm in arms:
        for (a, key), items in sorted(groups.items()):
            if a != arm:
                continue
            states = Counter(r["state"] for r in items)
            correct = sum(r["correct"] for r in items)
            out.append(dict(zip(by, key)) | dict(
                arm=arm, n=len(items), correct=correct, accuracy=round(correct / len(items), 4), invalid=states["invalid"],
                false_alarms=sum(r["false_alarm"] for r in items), misses=sum(r["miss"] for r in items),
                **({"none": states["none"], "other": states["other"]} if items[0]["kind"] != "binary" else {}),
                **majority(items)))
    return out


def flips(rows: list[dict], arm: str, reference: str, by=("role", "kind"), variant="base") -> list[dict]:
    """Same-question gains and losses of `arm` against `reference`."""
    base = {(r["question_id"], _key(r, by)): r for r in rows if r["arm"] == reference and r["variant"] == variant}
    groups = defaultdict(list)
    for row in rows:
        if row["arm"] == arm and row["variant"] == variant:
            groups[_key(row, by)].append(row)
    out = []
    for key, items in sorted(groups.items()):
        counts = Counter()
        for row in items:
            other = base.get((row["question_id"], key))
            if other is None:
                counts["unpaired"] += 1
            elif row["correct"] != other["correct"]:
                counts["rescued" if row["correct"] else "lost"] += 1
            else:
                counts["both-correct" if row["correct"] else "both-wrong"] += 1
        out.append(dict(zip(by, key)) | dict(arm=arm, reference=reference, n=len(items), **{k: counts[k] for k in (*FLIPS, "unpaired")}))
    return out


def both_correct(rows: list[dict], arm: str, variant="base") -> list[dict]:
    """Visible views that carry both a type and a location truth."""
    views = defaultdict(dict)
    for row in rows:
        if row["arm"] == arm and row["variant"] == variant and row["role"] == "visible" and row["kind"] != "binary":
            views[row["view_id"]][row["kind"]] = row["correct"]
    out = []
    for view, kinds in sorted(views.items()):
        if len(kinds) == 2:
            out.append(dict(arm=arm, view_id=view, both=all(kinds.values()), type=kinds["type"], location=kinds["location"]))
    return out


def transitions(rows: list[dict], base: str, arm: str, variant="base") -> dict:
    """Choice-question state transitions base -> arm, split by role."""
    lookup = {(r["arm"], r["question_id"]): r for r in rows if r["variant"] == variant}
    matrix = {role: {s: Counter() for s in STATES} for role in ("normal", "visible")}
    for row in rows:
        if row["arm"] == base and row["variant"] == variant and row["kind"] != "binary":
            other = lookup.get((arm, row["question_id"]))
            if other is not None:
                matrix[row["role"]][row["state"]][other["state"]] += 1
    return {role: {s: {t: c for t, c in counter.items()} for s, counter in mat.items() if any(counter.values())}
            for role, mat in matrix.items()}


def rank_of_truth(scores: dict, question: dict) -> dict:
    """Score-only read-out for visible items: truth rank once the no-defect option is removed."""
    if question["role"] != "visible" or question["kind"] == "binary":
        return {}
    concrete = {letter: value for letter, value in scores.items() if question["menu"][letter] != NONE}
    truth = question["truth_letter"]
    if truth not in concrete or not concrete:
        return {}
    ordered = sorted(concrete, key=lambda letter: (-concrete[letter], letter))
    best = max(value for letter, value in concrete.items() if letter != truth) if len(concrete) > 1 else float("nan")
    return dict(rank=ordered.index(truth) + 1, of=len(ordered), margin=concrete[truth] - best,
                top_tied=sum(value == concrete[ordered[0]] for value in concrete.values()) > 1)

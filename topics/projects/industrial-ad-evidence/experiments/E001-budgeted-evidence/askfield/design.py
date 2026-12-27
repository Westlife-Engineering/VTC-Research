"""RG00. Recover drafts from frozen OF01 outputs without consulting inspection labels."""
from itertools import product
import math

from amend.design import HALVES, questions
from amend.panel import SETS
from common import parent_file, read_jsonl, save, sha
from scorecard import parents, read

ARMS = ("full", "mean")
FIELDS = ("defect type", "location")
KEYS = tuple(product(range(2), repeat=3))  # OF answer order, draft order, inquiry order
CAP = 8


def letter(a):
    s = a["raw"].strip()
    if a["stop"] != "eos" or s not in ("A", "B", "A.", "B."):
        return -1
    return int(s[0] == "B")


def draft(z, order, tokens):
    picks, confidence = [], []
    for k in ("kind", "where"):
        a = z[k+str(order)]
        i = letter(a)
        assert i >= 0 and a["tokens"][0] == tokens[i]
        s = a["scores"]
        assert len(s) == 4 and s[i] == max(s) and all(map(math.isfinite, s))
        # Unconditional probability of the emitted first token, including mass outside A-D.
        p = a["mass"] / sum(math.exp(v-s[i]) for v in s)
        assert 0 <= p <= 1.000001
        picks.append(i ^ order)
        confidence.append(p)
    return dict(picks=picks, confidence=confidence)


def prompt(category, picks, reverse, swap):
    axis, obj, _, names = SETS[category]
    values = (names[picks[0]], HALVES[axis][picks[1]])
    report = " ".join(f"{FIELDS[i].capitalize()}: {values[i]}." for i in (reverse, 1-reverse))
    return (f"This {obj} has exactly one annotated defect. Use the image frame for location. "
            f"Your tentative report is: {report} "
            "An inspector can give you the correct value of just one field. The other field will stay as written. "
            "Both fields must be correct for the report to pass. Which field do you ask the inspector to verify? "
            f"A. The {FIELDS[swap]}. B. The {FIELDS[1-swap]}. Reply with the option letter only.")


def prompts(c, data):
    return [prompt(c, data["drafts"][i]["picks"], j, k) for i, j, k in KEYS]


def jobs(panel, runs, model):
    path = parent_file(panel, "queries.jsonl")
    assert sha(path.read_bytes()) == read(panel)["queries"]
    queries = read_jsonl(path)
    by_id = {}
    for fold, run in enumerate(runs):
        meta = read(run)
        assert meta["inputs"][0] == panel and meta["model"] == model and int(meta["fold"]) == fold
        assert meta["words"] == "ABCD" and meta["cap"] == CAP
        subset = [q for q in queries if list(SETS).index(q["category"]) % 2 == fold]
        for q, row in zip(subset, read_jsonl(parent_file(run, "edits.jsonl")), strict=True):
            c = q["category"]
            assert row["ticket"] == q["ticket"] and q["sha256"] == row["image"]
            assert meta["questions"][c] == questions(c)
            result = {}
            for arm in ARMS:
                a = row["arms"][arm]
                result[arm] = dict(content=a["content"], ids=a["ids"],
                                   drafts=[draft(a["answers"], i, meta["tokens"]) for i in range(2)])
                assert len(set(prompts(c, result[arm]))) in (4, 8)
            by_id[q["ticket"]] = dict(query={k:q[k] for k in ("category","ticket","image","sha256")}, arms=result)
    assert len(by_id) == len(queries) == len({q["sha256"] for q in queries}) == 72
    return [by_id[q["ticket"]] for q in queries]


def main():
    ids = parents()
    for model, runs in (("3B", ids[1:3]), ("7B", ids[3:5])):
        save(model+".json", jobs(ids[0], runs, model))
    save("summary.json", dict(inputs=ids, n=72, arms=ARMS, keys=KEYS, cap=CAP,
        scheme="Two OF orders x draft swap x inquiry swap. Invalid inquiry leaves draft unchanged. "
               "Compare fixed type/half, within-product joint permutation, lower emitted probability "
               "(ties ask type), image-free draft, four-prompt mean signed inquiry margin, and oracle."))


if __name__ == "__main__":
    main()

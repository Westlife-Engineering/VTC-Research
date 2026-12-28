"""J1 single-view training with two menu presentations of each question."""
from hashlib import sha256

import torch

from .objectives import SINGLES, shifted
from .score_io import NAMES, STEMS_V1, check


def second(q, field, *, same=False):
    """Copy a training question or rotate it left once, with a replayable second ID."""
    check(field in SINGLES and type(same) is bool, "J1 expects vis, type or loc")
    letters = q["letters"]
    names = NAMES[field]
    check(letters == list("ABCDEFGHI"[:len(names)]), "wrong option alphabet")
    ids = [q["option_ids"][l] for l in letters]
    check(set(ids) == names.keys() and len(ids) == len(set(ids)), "incomplete menu")
    check(all(q["options"][l] == names[k] for l,k in zip(letters, ids, strict=True)), "option drift")
    lines = [STEMS_V1["train"][field], *(f"{l}. {q['options'][l]}" for l in letters),
             "Answer with one option letter only."]
    check(q["prompt"] == "\n".join(lines), "expected original training prompt")
    t = q["target"]
    check(type(t) is int and 0 <= t < len(ids) and letters[t] == q["answer"]
          and ids[t] == q["semantic_answer"], "target drift")
    parent = q["question_id"]
    check(parent and "parent_question_id" not in q, "expected an original question")
    if same:
        qid = sha256((parent+"/repeat-original/"+q["prompt"]).encode()).hexdigest()
        other = dict(q, question_id=qid, options=q["options"].copy(), option_ids=q["option_ids"].copy())
    else:
        other = shifted(q)
    other.update(letters=letters.copy(), parent_question_id=parent, order_shift=int(not same))
    check(other["question_id"] != parent and other["option_ids"][other["answer"]] == ids[t], "second identity")
    return other


def loss(logits, original, alternate, mode):
    """Return mean six-way task CE and unweighted mean paired consistency.

    Each list holds three (packed, question) pairs in vis, type, loc order.
    The six full-vocabulary predictions must follow original then alternate.
    """
    from .worker import task_ce

    check(mode in ("same", "rotate", "semantic", "letter"), "unexpected J1 mode")
    check(len(original) == len(alternate) == 3 and logits.ndim == 2 and logits.shape[0] == 6,
          "expected two triplets of logits per workpiece")
    examples = [*original, *alternate]
    check(len({q["question_id"] for _,q in examples}) == 6, "duplicate presentation ID")
    aligned = []
    for i, (field, (first, q), (other, r)) in enumerate(zip(SINGLES, original, alternate, strict=True)):
        check(r == second(q, field, same=mode == "same"), "wrong second presentation")
        opts = first[2]
        check(list(opts) == list(other[2]) and len(opts) == len(q["letters"]) == len(set(opts))
              and min(opts) >= 0 and max(opts) < logits.shape[1], "answer token mismatch")
        if mode in ("semantic", "letter"):
            # Order the second distribution by the first question's semantic IDs.
            keys = [r["option_ids"][a] for a in r["letters"]]
            idx = ([opts[keys.index(q["option_ids"][a])] for a in q["letters"]]
                   if mode == "semantic" else list(opts))
            aligned.append((logits[i][opts], logits[i+3][idx]))
    scores = logits.float() if logits.dtype in (torch.bfloat16, torch.float16) else logits
    ce = task_ce(scores, examples).mean()
    if not aligned:
        return ce, ce*0.
    penalties = []
    for left, right in aligned:
        a, b = (x.to(scores.dtype).log_softmax(-1) for x in (left, right))
        penalties.append(0.5 * ((a.exp()-b.exp()) * (a-b)).sum())
    return ce, torch.stack(penalties).mean()

"""Post-hoc, paired decomposition of unchanged MCQ generations and original logits."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product
import math
from string import ascii_uppercase

import numpy as np

from ivt.estimates import cluster_counts
from .effects_reads import parsed, require
from .questions import NONE, OPTIONS


STATES = ("none", "correct_specific", "wrong_specific", "invalid")
METRICS = ("correct", "specific", "invalid", "specific_minus_none")
VISIBLE = ("true_top", "unique_true_top", "includes_true_top", "tied_top",
           "true_minus_competitor", "true_minus_none")


@dataclass(frozen=True)
class Choice:
    state: str
    values: dict


def score(result, labels, gold, side):
    """The non-null diagnostic never changes the original prompt or the decoded choice."""
    kind = gold["kind"]
    labels = tuple(labels)
    require(kind in OPTIONS and labels == tuple(ascii_uppercase[:len(OPTIONS[kind])]), "unexpected option order")
    menu, correct = gold["option_ids"], gold["answer"]
    require(menu.keys() == set(labels) and set(menu.values()) == OPTIONS[kind].keys()
            and len(menu) == len(set(menu.values())) and correct in menu and gold["semantic_answer"] == menu[correct]
            and gold["options"] == {c: OPTIONS[kind][menu[c]] for c in labels}, "invalid semantic menu or truth")
    visible = side == "visible"
    require(side in ("normal", "visible") and visible == (menu[correct] != NONE), "wrong side or truth")
    logits = tuple(result["option_logits"])
    require(len(logits) == len(labels) and all(math.isfinite(x) for x in logits)
            and result["option_ids"] == list(range(32, 32 + len(labels))),
            "expected original Qwen A-I option scores")
    first = dict(zip(labels, logits, strict=True))
    null, = [c for c in labels if menu[c] == NONE]
    specific = {c: v for c, v in first.items() if c != null}
    best = max(specific.values())
    chosen = parsed(result, labels)
    if chosen is None:
        state = "invalid"
    elif chosen == null:
        state = "none"
    elif chosen == correct:
        state = "correct_specific"
    else:
        state = "wrong_specific"
    fields = dict(correct=int(chosen == correct), specific=int(chosen in specific), invalid=int(chosen is None),
                  specific_minus_none=best - first[null])
    if visible:
        winners = {c for c in specific if specific[c] == best}
        fields.update(true_top=int(correct in winners) / len(winners),
                      unique_true_top=int(winners == {correct}), includes_true_top=int(correct in winners),
                      tied_top=int(len(winners) > 1),
                      true_minus_competitor=first[correct] - max(x for c, x in specific.items() if c != correct),
                      true_minus_none=first[correct] - first[null])
    return Choice(state, fields)


def summarize(cases, visible, seeds, *, repeats=2000, seed=42):
    """Each case contains one category and one or three complete (reference, tested) pairs."""
    fields = METRICS + (VISIBLE if visible else ())
    if not cases:
        return dict(n=0, categories=0), {}
    categories = []
    events, data = Counter(), []
    for piece in sorted(cases):
        category, records = cases[piece]
        require(len(records) == seeds and seeds in (1, 3), "incomplete seed set")
        categories.append(category)
        rows = []
        for a, b in records:
            require(all(c.state in STATES and tuple(c.values) == fields for c in (a, b)), "wrong side or fields")
            events[a.state, b.state] += 1
            rows.append([[a.values[m], b.values[m]] for m in fields])
        data.append(np.mean(rows, axis=0))
    n = len(data)
    require(sum(events.values()) == n * seeds, "lost transitions")
    matrix = {left + "_to_" + right: events[left, right]/seeds for left, right in product(STATES, repeat=2)}
    x = np.asarray(data, dtype=float)
    require(x.shape == (n, len(fields), 2) and np.isfinite(x).all(), "bad observation matrix")
    weights = cluster_counts(categories, repeats, seed)
    draws = weights @ (x[:, :, 1] - x[:, :, 0]) / n
    ci = np.quantile(draws, [.025, .975], axis=0)
    result = dict(n=n, categories=len(set(categories)))
    for j, m in enumerate(fields):
        a, b = x[:, j].mean(axis=0)
        result.update({f"ref_{m}": a, m: b, f"delta_{m}": b-a, f"delta_{m}_lo": ci[0, j],
                       f"delta_{m}_hi": ci[1, j]})
    win = "correct_specific" if visible else "none"
    gain = sum(value for (a, b), value in events.items() if a != win and b == win) / seeds
    loss = sum(value for (a, b), value in events.items() if a == win and b != win) / seeds
    require(math.isclose(gain-loss, n*result["delta_correct"], rel_tol=0., abs_tol=1e-9),
            "strict event totals do not reconstruct task performance")
    result.update(gained=gain, lost=loss)
    return result, matrix

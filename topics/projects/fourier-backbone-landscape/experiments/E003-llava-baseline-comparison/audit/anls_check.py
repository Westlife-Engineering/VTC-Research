"""Check that logged DocVQA scores are the true multi-reference ANLS.

lmms-eval issue #363 (2024-10-27): tasks whose target is a list (docvqa, infovqa) used to call a
metric once per reference and keep 1.0 if any reference scored. For anls that turns the score into
"does any reference reach similarity 0.5", which is higher than the mean ANLS. This script
recomputes each arm's logged scores with an independent implementation of the pinned definition
(lower-case, whitespace-normalised, character Levenshtein, below 0.5 counts as 0), and also the
number the pre-fix code path would have produced.

usage: anls_check.py <done.json>...
"""

import json
import sys
from collections import Counter
from pathlib import Path

from common import answer, scorer


def normal(text):
    return " ".join(text.strip().lower().split())


def levenshtein(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def similarity(prediction, reference):
    """(full similarity, pinned ANLS) of one prediction against one reference."""
    a, b = normal(prediction), normal(reference)
    value = 0.0 if max(len(a), len(b)) == 0 else 1.0 - levenshtein(a, b) / max(len(a), len(b))
    return value, (value if value >= 0.5 else 0.0)


obj, docs = scorer("docvqa_val")
for item in sys.argv[1:]:
    done = json.loads(Path(item).read_text())
    path, = Path(done["path"]).glob("*_samples_docvqa_val.jsonl")
    rows = [json.loads(line) for line in path.open() if line.strip()]
    values = [row["anls"] for row in rows]
    mine = [max(similarity(answer(row), ref)[1] for ref in docs[row["doc_id"]]["answers"]) for row in rows]
    pre_fix = sum(max(similarity(answer(row), ref)[0] for ref in docs[row["doc_id"]]["answers"]) >= 0.5
                  for row in rows)
    print(f"{done['arm']:11s} n={len(rows)} logged_mean={sum(values) / len(values):.4%} "
          f"independent_mean={sum(mine) / len(mine):.4%} mismatches={sum(abs(a - b) > 1e-9 for a, b in zip(mine, values))} "
          f"non_binary={sum(v not in (0.0, 1.0) for v in values)} exact_one={sum(v == 1.0 for v in values)} "
          f"pre_fix_path_hits={pre_fix} ({pre_fix / len(rows):.4%}) common={Counter(round(v, 2) for v in values).most_common(4)}")

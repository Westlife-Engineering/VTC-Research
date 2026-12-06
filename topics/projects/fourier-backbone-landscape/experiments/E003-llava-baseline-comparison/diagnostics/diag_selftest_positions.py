"""Self-test of the RefCOCO position checks on the recorded trace rows of the appended units (CPU only).

Usage: diag_selftest_positions.py   -> writes records/position-selftest.json and prints a summary

For the six units that do not assign positions from the tokens' indices (shuffle, spread and uniform on
both arms) this script

1. derives the positions of every recorded row a third time, here, from the written definitions (the entry
   and the acceptance have their own copies);
2. runs the acceptance's ``position_problems`` on every recorded row and expects no problem;
3. hands the acceptance deliberately wrong rows and expects a problem each time: the visual positions in
   reverse order, the positions of another expression (another seed), every position moved by one, the
   tokens' own ascending order in place of a shuffle, and two neighbours swapped in a spread or a uniform;
4. counts what each layout actually did: how many tokens stayed at their own position, in how many rows
   that happened, and in how many rows the positions ascend.

It cannot show that a definition is right (entry, acceptance and this file share the seeds and the formulas);
it shows that the three copies agree on every recorded row and that the acceptance notices the mistakes listed.
"""

import json
import random
import sys
import time
from pathlib import Path

import diag_common as common
import diag_accept_refcoco as acc

UNITS = {
    "diag-refcoco-cdpruner-shuffle": "shuffle", "diag-refcoco-visionzip-shuffle": "shuffle",
    "diag-refcoco-cdpruner-spread": "spread", "diag-refcoco-visionzip-spread": "spread",
    "diag-refcoco-cdpruner-uniform": "uniform", "diag-refcoco-visionzip-uniform": "uniform",
}


def here(mode, indices, seed, p, arm):
    """The written definition of each layout, in this file's own words."""
    k, width = len(indices), 576 + int(arm == "visionzip")
    if mode == "shuffle":
        return random.Random("diag-shuffle:%d" % seed).sample([p + i for i in indices], k)
    if mode == "spread":
        return sorted(random.Random("diag-spread:%d" % seed).sample(list(range(p, p + width)), k))
    return [p + (2 * j * (width - 1) + (k - 1)) // (2 * (k - 1)) for j in range(k)]  # nearest integer, halves up


def wrong_rows(row, mode, seed, p, k):
    """The same row with its visual positions replaced by a mistake the acceptance must notice."""
    whole, head, tail = row["prefill_positions"], row["prefill_positions"][:p], row["prefill_positions"][p + k:]
    visual, own = whole[p:p + k], [p + i for i in row["sequence_indices"]]
    text = row["prefill_positions"][p:p + k]
    yield "visual positions in reverse order", head + visual[::-1] + tail
    if mode in ("shuffle", "spread"):
        yield "the positions of the next expression", head + here(mode, row["sequence_indices"], seed + 1, p, row["arm"]) + tail
    yield "every visual position moved by one", head + [x + 1 for x in visual] + tail
    if mode == "shuffle":
        yield "the tokens' own ascending order (no permutation)", head + own + tail
    else:
        swapped = list(text)
        swapped[5], swapped[6] = swapped[6], swapped[5]
        yield "two neighbours swapped (no longer ascending)", head + swapped + tail


def main():
    out = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), acceptance_script=common.digest(Path(acc.__file__)),
               entry_versions={}, units={})
    problems = []
    for unit, mode in UNITS.items():
        accepted = sorted(p for p in (common.RUNS / unit).glob("formal-*/")
                          if (p / "acceptance.json").exists() and "-pre-" not in p.name)
        if not accepted:
            problems.append(f"{unit}: no accepted attempt")
            continue
        record = json.loads((accepted[-1] / "acceptance.json").read_text())
        seen, stat = set(), dict(mode=mode, arm=record["arm"], rows=0, tokens=0, tokens_at_own_position=0,
                                 rows_with_a_token_at_its_own_position=0, ascending_rows=0, rederived_equal_rows=0,
                                 mutations={})
        for attempt in record["attempts"]:
            out["entry_versions"].setdefault(attempt["path"], attempt["code"]["diag_entry.py"])
            for row in common.lines(Path(attempt["path"]) / "diag-trace.jsonl"):
                if row["pass_name"] != mode or row["subset_doc"] in seen:
                    continue
                seen.add(row["subset_doc"])
                p, k = row["p"], row["k"]
                seed = int(row.get("origin", row["subset_doc"]))
                visual = row["prefill_positions"][p:p + k]
                found = acc.position_problems(row, mode, f"{row['subset_doc']}/{mode}")
                problems += found
                stat["rederived_equal_rows"] += visual == here(mode, row["sequence_indices"], seed, p, row["arm"])
                own = [p + i for i in row["sequence_indices"]]
                at_own = sum(a == b for a, b in zip(visual, own))
                stat["rows"] += 1
                stat["tokens"] += k
                stat["tokens_at_own_position"] += at_own
                stat["rows_with_a_token_at_its_own_position"] += at_own > 0
                stat["ascending_rows"] += visual == sorted(visual)
                for name, positions in wrong_rows(row, mode, seed, p, k):
                    caught = bool(acc.position_problems(dict(row, prefill_positions=positions), mode, "mutated"))
                    stat["mutations"][name] = stat["mutations"].get(name, 0) + caught
        expected = stat["rows"]
        if not (stat["rederived_equal_rows"] == expected and all(v == expected for v in stat["mutations"].values())):
            problems.append(f"{unit}: self-test incomplete {stat}")
        out["units"][unit] = stat
    out["problems"] = problems
    (common.RECORDS / "position-selftest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    for unit, s in out["units"].items():
        print(f"{unit:34s} rows {s['rows']} rederived equal {s['rederived_equal_rows']} mutations caught "
              f"{sum(s['mutations'].values())}/{len(s['mutations']) * s['rows']} | tokens at own position "
              f"{s['tokens_at_own_position']}/{s['tokens']} in {s['rows_with_a_token_at_its_own_position']} rows | ascending rows {s['ascending_rows']}")
    print("entry versions:", sorted(set(out["entry_versions"].values())))
    print("problems:", problems or "none")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

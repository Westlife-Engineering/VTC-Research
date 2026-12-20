"""Recover exact launcher outputs for the frozen Real-IAD timing panels."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

from .registry import check_state
from .time_export import ARMS, LENGTHS, PREFIXES, PROJECTIONS, RESIZES, TARGETS
from .timewave import DIRECTIONS, read_plan, read_state

PANELS = ("quick", "cal", "planning", "wall", "main")


def expected(panel):
    """One key per paired unit. Planning deliberately ignores later projection diagnostics."""
    if panel not in PANELS:
        raise ValueError(panel)
    scope = panel if panel in ("quick", "cal") else "main"
    candidates = {"cal": (*RESIZES, *TARGETS), "quick": (*PREFIXES, "vs-3", "vs-8"),
                  "planning": TARGETS}.get(panel, ARMS)
    return set(product((scope,), (672, 1024) if scope == "quick" else (672,),
                       range(4 if scope == "main" else 1), candidates,
                       ("last",) if panel == "planning" else PROJECTIONS,
                       ("wall", "segments") if panel == "main" else ("wall",)))


def replaced(unit, state):
    # Declared before starting the replacement waves. No partially accepted unit can move.
    slot = (unit["scope"], unit["edge"], unit["shard"], unit["gpu"], unit["suite"])
    quick = slot == ("quick", 672, 0, 3, "wall") and (unit["candidate"], unit["projection"]) == ("prefix-8", "last")
    segment = slot in {("main", 672, 0, 5, "segments"), ("main", 672, 3, 1, "segments")}
    if not (quick or segment) or state["accepted"]:
        return False
    attempts = state["attempts"]
    if quick and len(attempts) != 24:
        return False
    if not attempts:
        return state["status"] == "pending"
    return state["status"] == "failed" and all(
        a["status"] == "failed" and "unhealthy arm" in a.get("error", "") for a in attempts)


def collect(panel, waves):
    needed = expected(panel)
    jobs = {}
    for root in waves:
        plan = read_plan(root)
        for unit in plan["units"]:
            key = tuple(unit[k] for k in ("scope", "edge", "shard", "candidate", "projection", "suite"))
            if key not in needed:
                if panel == "planning" and key in expected("wall"):
                    continue
                raise ValueError(f"unexpected timing input {key}")
            state = read_state(root, plan, unit)
            check_state(plan, unit, state)
            if (unit["lengths"] != ([8] if panel == "cal" else list(LENGTHS))
                    or unit.get("setup_full_requests", 0) != (0 if key[:2] == ("quick", 672) else 8)):
                raise ValueError(f"changed setup {key}")
            if replaced(unit, state):
                continue
            if key in jobs or state["status"] != "complete":
                raise ValueError(f"duplicate or incomplete pair {key}")
            paths = []
            for direction in DIRECTIONS:
                accepted = state["accepted"][direction]
                pair = state["attempts"][accepted["attempt"] - 1]
                if accepted["paths"] != [a["directory"] for a in pair["arms"]]:
                    raise ValueError(f"mismatched launcher paths {key}")
                paths.extend(accepted["paths"])
            jobs[key] = paths
    if jobs.keys() != needed:
        raise ValueError(f"missing timing units {sorted(needed - jobs.keys())}")
    outputs = [p for key in sorted(jobs) for p in jobs[key]]
    if len(set(outputs)) != 4 * len(needed):
        raise ValueError("duplicated outputs")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("waves", nargs="+", type=Path)
    args = parser.parse_args()
    print(*collect(args.panel, args.waves), sep="\n")

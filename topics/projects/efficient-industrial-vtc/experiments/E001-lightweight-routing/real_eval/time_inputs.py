"""Recover exact launcher outputs for the frozen Real-IAD timing panels."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

from .registry import check_state, timing_arm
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


def owner(root, plan, state, pair):
    """Resolve only the selected unit. A continuing wave can reuse a parent direction."""
    unit = state["unit"]
    seen = set()
    while plan.get("parent"):
        binding = plan["parent"]
        parent = Path(binding["path"]).resolve()
        file = parent / "plan.json"
        if parent in seen or sha256(file.read_bytes()).hexdigest() != binding["sha256"]:
            raise ValueError("changed timing parent")
        seen.add(parent)
        previous = read_plan(parent)
        if previous["id"] != binding["plan_id"] or previous["run_root"] != plan["run_root"]:
            raise ValueError("wrong timing parent identity")
        old_file = parent / "units" / (unit["id"] + ".json")
        locked = binding["state_sha256"].get(unit["id"])
        historic = sha256(old_file.read_bytes()).hexdigest() if old_file.exists() else None
        if historic != locked or unit not in previous["units"]:
            raise ValueError("changed timing parent state")
        prior = read_state(parent, previous, unit)
        check_state(previous, unit, prior)
        n = len(prior["attempts"])
        if state["attempts"][:n] != prior["attempts"]:
            raise ValueError("changed historical timing attempt")
        if n < pair["number"]:
            break
        root, plan, state = parent, previous, prior
    return SimpleNamespace(path=root.resolve(), plan=plan)


def verify_pair(root, plan, state, pair, accepted):
    wave = owner(root, plan, state, pair)
    jobs = [timing_arm(Path(plan["run_root"]), wave, state, pair, arm, None, None)[1]
            for arm in pair["arms"]]
    if (len(jobs) != 2 or any(not j or ["gpu41", j.request["device"]] != accepted["device"]
                              for j in jobs) or jobs[0].context["affinity"] != jobs[1].context["affinity"]):
        raise ValueError("accepted timing device or affinity disagrees with launcher")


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
                verify_pair(root, plan, state, pair, accepted)
                paths.extend(accepted["paths"])
            jobs[key] = paths
    if jobs.keys() != needed:
        raise ValueError(f"missing timing units {sorted(needed - jobs.keys())}")
    outputs = [p for key in sorted(jobs) for p in jobs[key]]
    if len(set(outputs)) != 4 * len(needed):
        raise ValueError("duplicated outputs")
    return outputs


def planning_receipts(summary):
    """One invariant record per accepted pair, across the three fixed workloads."""
    result = {}
    if summary["issues"]:
        raise ValueError("unresolved timing issues")
    for g in summary["pair_groups"]:
        key = tuple(g[k] for k in ("scope", "edge", "projection", "suite"))
        if key != ("main", 672, "last", "wall") or g["candidate"] not in TARGETS:
            continue
        if not g["complete"] or g["missing"] or len(g["pairs"]) != 8:
            raise ValueError("incomplete timing group")
        for p in g["pairs"]:
            key = (g["candidate"], p["shard"], p["direction"])
            slot = result.setdefault(key, {})
            if g["fixed"] in slot:
                raise ValueError("duplicate planning workload")
            slot[g["fixed"]] = (tuple(p["gpu"]), p["full"], p["candidate"],
                                 p["full_exit_sha256"], p["candidate_exit_sha256"])
    if (result.keys() != set(product(TARGETS, range(4), DIRECTIONS))
            or any(x.keys() != set(LENGTHS) or len(set(x.values())) != 1 for x in result.values())):
        raise ValueError("incorrect timing selection or workloads")
    pairs = {k: v[0] for k, v in result.items()}
    if (len({p[i] for p in pairs.values() for i in (1, 2)}) != 2*len(pairs)
            or len({p[i] for p in pairs.values() for i in (3, 4)}) != 2*len(pairs)
            or any(p[0] != pairs[c, s, "forward"][0] for (c, s, _), p in pairs.items())):
        raise ValueError("reused receipt or inconsistent timing assignment")
    return pairs


def compare(planning, pin, main, main_pin):
    def load(path, digest):
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("changed summary")
        return json.loads(raw)
    source, final = load(planning, pin), load(main, main_pin)
    match = planning_receipts(source)
    if (source["design_sha256"] != final["design_sha256"] or match != planning_receipts(final)
            or not final["projection_audited"]):
        raise ValueError("timing retest or design panels differ")
    return len(match)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=(*PANELS, "compare"))
    parser.add_argument("waves", nargs="+", type=Path)
    args = parser.parse_args()
    if args.panel == "compare":
        if len(args.waves) != 4:
            parser.error("compare needs PLANNING SHA256 MAIN SHA256")
        p, h, m, u = args.waves
        print(compare(p, str(h), m, str(u)), "matched planning pairs")
    else:
        print(*collect(args.panel, args.waves), sep="\n")

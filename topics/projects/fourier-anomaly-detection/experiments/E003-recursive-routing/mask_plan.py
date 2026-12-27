"""R126 and TA10. Fixed in advance, one 672 grid and a common backend in all paths."""
from __future__ import annotations

FULL, P, M, SMALL = "Full", "P61-160510", "merger-only", "ag_random_16"
OVERLAP, PARENT, LOCAL = "r94_11", "r69_mad", "r35_j_local"
PROBES = [OVERLAP, FULL]
NATIVE = [OVERLAP, FULL, SMALL, PARENT, M]
BASE = NATIVE + ["AP192", "A192", "ag", "uniform", P, LOCAL]
DOC = "records/R126.md"
CLOCK = "records/TA10.md"


def mode(arm):
    prefix, sep, suffix = arm.partition("__")
    if not sep:
        assert arm in NATIVE
        return "native"
    assert prefix in ("bounds", "reuse")
    assert suffix in (PROBES if prefix == "bounds" else BASE)
    return prefix


def base(arm):
    return arm if mode(arm) == "native" else arm.split("__")[1]


def opt(arm):
    assert arm in BASE
    return "reuse__" + arm


def step(arm):
    assert arm in PROBES
    return "bounds__" + arm


ARMS = [OVERLAP, opt("uniform"), step(FULL), opt(SMALL), PARENT,
        opt(OVERLAP), opt("AP192"), FULL, opt(LOCAL), opt(PARENT),
        SMALL, opt(FULL), opt("ag"), step(OVERLAP), opt(M), opt(P), M, opt("A192")]
PAIRS = [[opt(a), a] for a in NATIVE]
PAIRS += [[step(a), a] for a in PROBES] + [[opt(a), step(a)] for a in PROBES]
PAIRS += [[opt(OVERLAP), opt(a)] for a in BASE if a != OVERLAP]
PAIRS += [[OVERLAP, a] for a in NATIVE if a != OVERLAP]
PAIRS += [[opt(a), opt(FULL)] for a in BASE if a not in PROBES]
PAIRS += [[opt(SMALL), opt("ag")], [opt(LOCAL), opt(SMALL)]]
assert len(ARMS) == len(set(ARMS)) == len(NATIVE) + len(PROBES) + len(BASE)
assert {base(a) for a in ARMS} == set(BASE)
assert len(PAIRS) == len({tuple(x) for x in PAIRS}) and set(sum(PAIRS, [])) == set(ARMS)

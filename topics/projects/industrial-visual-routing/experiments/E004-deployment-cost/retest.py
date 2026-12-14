"""Repeat only full pairs lacking an eligible attempt, preserving frozen protocols."""

from __future__ import annotations
from timing_health import review
from dispatch import *
from shared.evidence import idrun


def subset(base, missing):
    derived = []
    for t in base:
        part, l = t["task"], t["labels"][1]
        proto = [p for p in t["protocols"] if (part, l, p["fixed"]) in missing]
        if proto:
            derived.append(
                dict(t, protocols=proto, predictions=sum(2 * (p["warm"] + p["count"]) for p in proto))
            )
    assert {(t["task"], t["labels"][1], p["fixed"]) for t in derived for p in t["protocols"]} == missing
    # Longest jobs first. Internal phase and request order is unchanged.
    return sorted(derived, key=lambda t: -sum(p["fixed"] + 16 for p in t["protocols"]))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--parents", nargs="+", required=True)
    cli.add_argument("--devices", type=int, choices=range(1, 9), default=8)
    args = cli.parse_args()
    runs = [idrun(t) for t in args.parents]
    ledger, missing = review(runs)
    print(iso(), "remaining", len(missing), sorted(missing), flush=True)
    if not missing:
        return
    ref = load(runs[0] / "config.json")
    selected = subset(ref["jobs"], missing)
    candidates = list(dict.fromkeys(t["labels"][1] for t in selected))
    run = configure_timing(args.tag, ref["scale"], ref["suite"], args.parents, candidates)
    cfg = load(run / "config.json")
    assert cfg["files"] == ref["files"]
    cfg.update(
        jobs=selected,
        eligibility=ledger,
        retry_policy="earliest clean pair, warm and measured, identical length and phases in a fresh process",
        parent_receipts={r.name: digest(r / "complete.json") for r in runs},
    )
    atomic(run / "config.json", cfg)
    print(iso(), run, len(selected), sum(t["predictions"] for t in selected), flush=True)
    dispatch(run, min(args.devices, len(selected)))


if __name__ == "__main__":
    main()

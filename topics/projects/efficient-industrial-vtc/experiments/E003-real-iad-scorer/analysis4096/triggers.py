"""Reproduce the two preregistered supplemental-control decisions (S0-LOCK.md)."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import fmean, median

from blocks import HEADS, decision
from s0.checkpoint import read_state
from s0.records import atomic_bytes, canonical, code_fingerprint, read_json, sha_file


def oscillation(values):
    """All overlapping ten-epoch windows. Flat steps cannot contribute a reversal."""
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("non-finite or negative gradient/loss")
    hits = []
    for end in range(10, len(values)+1):
        window = values[end-10:end]
        diffs = [y-x for x,y in zip(window, window[1:])]
        reversals = sum(x*y < 0 for x,y in zip(diffs, diffs[1:]))
        jumps = sum(abs(delta) > .05 * old for delta,old in zip(diffs, window))
        if reversals >= 6 and jumps >= 5:
            hits.append(dict(first=end-9, last=end, reversals=reversals, jumps=jumps))
    return hits


def decline(losses, scores, epochs):
    if len(epochs) != 3 or len(losses) != 3 or len(scores) != 3:
        raise ValueError("three consecutive observations are required")
    if not all(math.isfinite(x) and 0 <= x for x in (*scores, *losses)) or max(scores)>1:
        raise ValueError("non-finite or out-of-range metric")
    loss_down = losses[0] > losses[1] > losses[2]
    drops_pp = [100*(a-b) for a,b in zip(scores, scores[1:])]
    # The statistic is in percentage points. Allow only floating point round-off at equality.
    triggered = loss_down and min(drops_pp) >= .25 - 1e-12 and sum(drops_pp) >= 1 - 1e-12
    return dict(epochs=epochs, losses=losses, scores=scores, drops_pp=drops_pp,
                train_decreasing=loss_down, trigger=triggered)


def inspect(loss, scores, norms):
    n = len(loss)
    if (n < 20 or n%10 or len(norms)!=n or
            set(scores) != (set(range(1,21)) | set(range(30,n+1,10)))):
        raise ValueError("incomplete main or extension history")
    spans = [list(range(a,a+5)) for a in (6, 11, 16)]
    windows = [decline([fmean(loss[e-1] for e in span) for span in spans],
                       [fmean(scores[e] for e in span) for span in spans], spans)]
    for end in range(40,n+1,10):
        epochs = [end-20,end-10,end]
        windows.append(decline([loss[i-1] for i in epochs], [scores[i] for i in epochs], epochs))
    bce, grad = oscillation(loss), oscillation(norms)
    return dict(epochs=n, loss_oscillation=bce, gradient_oscillation=grad,
                overfit_windows=windows, reduced_lr=bool(bce or grad),
                expanded=any(w["trigger"] for w in windows), median_preclip_norms=norms)


def audit(formal, stop, expected):
    hashes, primary = {}, {}
    before = None
    for end in range(20,stop+1,10):
        path = formal / f"decision-{end:03d}.json"
        record = read_json(path, expected if end==stop else None)
        hashes[str(end)] = sha_file(path)
        observed = {}
        if before and (not before["extend"] or before["next_epoch"] != end):
            raise ValueError("continued beyond the predeclared stopping condition")
        for head in HEADS:
            entry = record["heads"][head]
            directory = formal / f"epoch-{end:03d}" / head
            if directory.resolve() != Path(entry["directory"]):
                raise ValueError("mismatched training directory")
            run = read_json(directory / "run.json", entry["run_sha256"])
            summary = read_json(directory / "summary.json", entry["summary_sha256"])
            if before:
                prior = before["heads"][head]
                if any(run["parent"][k] != prior[k] for k in ("summary_sha256","run_sha256","directory")):
                    raise ValueError("mismatched predecessor")
            observed[head] = directory.resolve(), run, summary, entry["summary_sha256"]
            series = primary.setdefault(head, dict(loss=[], scores={}))
            for row in summary["train_epochs"]:
                assert row["epoch"] == 1+len(series["loss"])
                series["loss"].append(row["train_loss"])
            series["scores"].update({r["epoch"]: r["validation"]["metrics"]["selection_score"]
                                      for r in summary["epochs"]})
        if decision(end, observed, code_fingerprint()) != record:
            raise ValueError("inconsistent decision or code")
        before = record
    findings = {}
    for head, series in primary.items():
        directory, run, summary, _ = observed[head]
        state, digest = read_state(directory, summary["run_sha256"])
        assert digest == summary["state_sha256"]
        assert len(state["losses"]) == len(state["gradient_norms"]) == 256*stop
        norms = []
        for idx, loss in enumerate(series["loss"]):
            subset = slice(idx*256, (idx+1)*256)
            assert math.isclose(fmean(state["losses"][subset]), loss, rel_tol=1e-12)
            grads = state["gradient_norms"][subset]
            assert all(math.isfinite(v) and v >= 0 for v in grads)
            norms.append(median(grads))
        findings[head] = inspect(series["loss"], series["scores"], norms)
    return dict(schema="real-iad-s0-control-triggers-v1", through_epoch=stop, heads=findings,
                reduced_lr=any(r["reduced_lr"] for r in findings.values()),
                expanded=any(r["expanded"] for r in findings.values()),
                decisions=hashes, still_training=before["extend"], code_sha256=sha_file(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal", required=True, type=Path)
    parser.add_argument("--end", required=True, type=int)
    parser.add_argument("--decision-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    assert __debug__ and args.end >= 20 and args.end%10 == 0
    report = audit(args.formal, args.end, args.decision_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(args.output, canonical(report))
    print(args.end, "expanded", report["expanded"], "reduced_lr", report["reduced_lr"],
          "sha256", sha_file(args.output))

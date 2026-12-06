"""Re-evaluate one finished attempt with the current launcher rules (CPU only).

Usage: diag_restate.py <attempt> --reason "<why the recorded state is not trusted>"

The launcher that ran the first CDPruner formal attempt expected one trace row per planned document
and did not count the replay rows, so a complete run (955 + 67 rows) was recorded as failed. This
recomputes the expected rows and the acceptance checks, rewrites ``done.json`` with the previous
values kept under ``restated``, and appends a ledger row.
"""

import json
import sys
import time
from pathlib import Path

import diag_run as launcher

UNIT = "unit"


def main(argv):
    if len(argv) != 3 or argv[1] != "--reason":
        raise SystemExit(__doc__)
    attempt = Path(argv[0])
    done = json.loads((attempt / "done.json").read_text())
    if "restated" in done:
        raise SystemExit("The attempt was already re-evaluated")
    unit = launcher.UNITS[done[UNIT]]
    plan = json.loads(Path(done["plan"]).read_text())
    keys = list(plan["docs"])[:done["limit"]] if done["limit"] else list(plan["docs"])
    expected = len(keys) + sum(bool(plan["docs"][key]["replay"]) for key in keys)
    lines = sum(1 for _ in (attempt / "diag-trace.jsonl").open())
    passed = (done["exit_code"] == 0 and lines == expected
              and bool(list(attempt.glob("*_samples_*.jsonl"))))
    check = launcher.verify(attempt, unit) if passed else None
    state = "passed" if passed and not check["problems"] else "failed"
    previous = dict(state=done["state"], expected_trace_lines=done["expected_trace_lines"],
                    diag_trace_lines=done["diag_trace_lines"], verification=done.get("verification"))
    done.update(state=state, expected_trace_lines=expected, diag_trace_lines=lines, verification=check,
                restated=dict(at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), reason=argv[2], previous=previous))
    launcher.write(attempt / "done.json", done)
    (attempt.parent / f"{done['tag']}-latest.json").write_text(json.dumps(done, indent=2) + "\n")
    with launcher.LEDGER.open("a") as stream:
        stream.write(json.dumps(dict(unit=done[UNIT], tag=done["tag"], try_=done["try_"], attempt=str(attempt),
                                     cards=done["cards"], split=done["split"], started=done["started"],
                                     ended=done["ended"], gpu_seconds=0.0, trace=f"{lines}/{expected}",
                                     state=state, note=f"re-evaluation of the recorded state; {argv[2]}")) + "\n")
    print(json.dumps(dict(state=state, previous=previous, expected_trace_lines=expected, diag_trace_lines=lines,
                          verification=None if check is None else dict(
                              problems=len(check["problems"]), first=check["problems"][:10])), indent=1,
                     ensure_ascii=False))
    return 0 if state == "passed" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

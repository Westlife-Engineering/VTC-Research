"""Share of each accepted unit's runtime during which other users' processes sat on its own cards."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from common import DEFAULT_OUTPUT

OWNER = "zengzx"


def on_pair(row, uuids):
    return [app for app in row["apps"] if app[0] in uuids]


def unit_share(window, uuids):
    """Only the time our own process was resident counts; loading time has no co-tenant of ours."""
    mine = {app[1] for row in window for app in on_pair(row, uuids) if app[3] == OWNER}
    resident = [row for row in window if any(app[1] in mine for app in on_pair(row, uuids))]
    if not resident:
        return dict(samples=len(window), resident_samples=0)

    def share(test):
        return round(100 * sum(test(row) for row in resident) / len(resident), 1)

    return dict(
        samples=len(window), resident_samples=len(resident), our_pids=sorted(mine),
        resident_minutes=round((resident[-1]["t"] - resident[0]["t"]) / 60, 1),
        foreign_process_count=len({app[1] for row in resident for app in on_pair(row, uuids)
                                   if app[3] != OWNER}),
        any_card_foreign_pct=share(lambda row: any(app[3] != OWNER for app in on_pair(row, uuids))),
        per_card_foreign_pct={uuid[-12:]: share(
            lambda row, uuid=uuid: any(app[3] != OWNER for app in on_pair(row, [uuid])))
            for uuid in uuids})


def accepted(root):
    for path in sorted(root.glob("full-*/*/*/done.json")) + sorted(root.glob("formal-*/*/done.json")):
        done = json.loads(path.read_text())
        if done.get("state") == "passed":
            chunk = done.get("chunk")
            yield ("refcoco" if chunk else "quality",
                   f"{done['arm']}/{chunk}" if chunk else done["unit"], done)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUT)
    opts = parser.parse_args()
    with (opts.root / "telemetry.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream if '"apps"' in line]
    report, chunks = defaultdict(dict), defaultdict(list)
    for kind, unit, done in accepted(opts.root):
        window = [row for row in rows if done["started"] <= row["t"] <= done["ended"]]
        if window:
            row = dict(cards=done["cards"], **unit_share(window, done["uuids"]))
            if kind == "refcoco":
                chunks[unit.split("/")[0]].append(row)
            else:
                report[kind][unit] = row
    for arm, parts in chunks.items():
        total = sum(part["resident_samples"] for part in parts)
        report["refcoco"][arm] = dict(
            chunks=len(parts), resident_minutes=round(sum(p["resident_minutes"] for p in parts), 1),
            any_card_foreign_pct=round(sum(p["any_card_foreign_pct"] * p["resident_samples"]
                                           for p in parts) / max(1, total), 1),
            cards=sorted({tuple(part["cards"]) for part in parts}))
    (opts.root / "acceptance").mkdir(exist_ok=True)
    (opts.root / "acceptance/cotenancy.json").write_text(json.dumps(report, indent=2) + "\n")
    for kind, units in sorted(report.items()):
        print(f"{kind}: {len(units)} units")
        for unit, row in sorted(units.items()):
            print(f"  {unit:27s} cards={row.get('cards')} minutes={row.get('resident_minutes')} "
                  f"foreign_any={row.get('any_card_foreign_pct')}% per_card={row.get('per_card_foreign_pct')} "
                  f"foreign_processes={row.get('foreign_process_count')}")


if __name__ == "__main__":
    main()

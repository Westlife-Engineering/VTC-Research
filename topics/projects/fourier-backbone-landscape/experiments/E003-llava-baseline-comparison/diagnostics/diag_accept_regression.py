"""Regression record of the RefCOCO acceptance (CPU only).

Usage: diag_accept_regression.py <snapshot of diag_accept_refcoco.py> <unit> [<unit> ...]
       -> writes records/acceptance-regression.json

A change to the acceptance must not alter what it decides for the units accepted before it. The snapshot named
on the command line (the copy an earlier attempt launched with) and the current file both re-accept scratch
copies of each unit's accepted formal attempt and of its last smoke attempt: symlinks to the stored files, new
output files in a temporary directory that is deleted afterwards. The stored records are not touched. A
record counts as the same when, with the script's own name and hash and the scratch path removed, the two
outputs are equal, the paired rows are byte-identical and neither version reports a problem. A record that
differs only by fields the later version adds (no common field with another value, nothing removed, paired rows
identical, same number of problems) is listed as ``added_fields_only`` with the fields; anything else is a
difference and makes the script exit with 1.
"""

import hashlib
import importlib.util
import json
import re
import shutil
import sys
import tempfile
import time
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import diag_common as common
import diag_accept_refcoco as current

OUTPUTS = ("acceptance.json", "paired.jsonl", "check.json")


def load_snapshot(path):
    spec = importlib.util.spec_from_file_location("snapshot_diag_accept_refcoco", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # the audit helper it imports is already on sys.path
    return module


def clone(original, folder):
    """A scratch copy of one attempt directory: symlinks to everything but the acceptance outputs."""
    target = folder / original.parent.name / original.name
    target.mkdir(parents=True)
    for item in original.iterdir():
        if item.name not in OUTPUTS:
            (target / item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
    return target


def normal(text, scratch):
    text = re.sub(r'"acceptance_script": \{[^}]*\}', '"acceptance_script": {}', text)
    return "\n".join(line.replace(str(scratch), "<attempt>") for line in text.split("\n"))


def leaves(value, prefix=()):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaves(item, prefix + (str(key),))
    elif isinstance(value, list):
        for item in value:
            yield from leaves(item, prefix + ("[]",))
    else:
        yield "/".join(prefix), value


def fields(before, after):
    """The JSON paths (list indices written []) whose value changed, were added or were removed."""
    old, new = dict(leaves(before)), dict(leaves(after))
    return dict(changed=sorted(k for k in old if k in new and old[k] != new[k]),
                added=sorted(k for k in new if k not in old), removed=sorted(k for k in old if k not in new))


def attempts(unit):
    root = common.RUNS / unit
    formal = sorted(p for p in root.glob("formal-*/") if (p / "acceptance.json").exists() and "-pre-" not in p.name)
    smoke = sorted(p for p in root.glob("formal-pre-*/") if p.is_dir())
    return [("formal", formal[-1], False)] + ([("smoke", smoke[-1], True)] if smoke else [])


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    snapshot_path, units = Path(argv[0]), argv[1:]
    snapshot = load_snapshot(snapshot_path)
    out = dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        current=dict(file=Path(current.__file__).name, sha256=common.digest(Path(current.__file__).resolve())),
        snapshot=dict(path=str(snapshot_path), sha256=common.digest(snapshot_path)),
        units={}, records=0, identical=0, fields_added_since_the_snapshot=[], differing=[])
    folder = Path(tempfile.mkdtemp(prefix="diag-accept-regression-"))
    added = set()
    try:
        for unit in units:
            for kind, original, partial in attempts(unit):
                texts, reports, paired = {}, {}, {}
                for name, module in (("snapshot", snapshot), ("current", current)):
                    scratch = clone(original, folder / name)
                    with redirect_stdout(StringIO()):
                        report = module.check([scratch], partial=partial)
                    written = "check.json" if partial else "acceptance.json"
                    texts[name] = normal((scratch / written).read_text(), scratch)
                    reports[name] = report
                    if not partial:
                        paired[name] = normal((scratch / "paired.jsonl").read_text(), scratch)
                difference = fields(json.loads(texts["snapshot"]), json.loads(texts["current"]))  # scratch paths removed
                problems = [len(reports["snapshot"]["problems"]), len(reports["current"]["problems"])]
                identical = texts["snapshot"] == texts["current"] and problems[1] == 0
                added_only = (not difference["changed"] and not difference["removed"] and problems[0] == problems[1] == 0
                              and (partial or paired["snapshot"] == paired["current"]))
                out["units"].setdefault(unit, {})[kind] = dict(
                    attempt=original.name, identical=identical, added_fields_only=added_only, problems=problems,
                    changed=difference["changed"], added_fields=difference["added"], removed=difference["removed"],
                    paired_identical=None if partial else paired["snapshot"] == paired["current"])
                out["records"] += 1
                out["identical"] += identical
                added |= set(difference["added"])
                if not (identical or added_only):
                    out["differing"].append(f"{unit}/{kind}")
        out["fields_added_since_the_snapshot"] = sorted(added)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    (common.RECORDS / "acceptance-regression.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    for unit, kinds in out["units"].items():
        print(f"{unit:34s}", {kind: ("identical" if v["identical"] else "added fields only" if v["added_fields_only"] else "DIFFERS")
                             for kind, v in kinds.items()})
    print(f"records compared: {out['records']}; identical {out['identical']}; differing: {out['differing'] or 'none'}")
    print("fields added since the snapshot:", out["fields_added_since_the_snapshot"])
    print("snapshot", out["snapshot"]["sha256"][:8], "current", out["current"]["sha256"][:8])
    return 1 if out["differing"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Check realized Real-IAD panel separation against the S0 caches before evaluation."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from diagnostics.controls import review_inputs
from diagnostics.runner import DESIGN_FEATURES, TRAIN
from ivt.spec import RUNS
from real_eval.stimuli import DESIGN

KEYS = ("view_id", "group_id", "object_id", "source_sha256", "rgb_sha256")
SIZES = {"train": 4096, "validation": 512, "calibration": 240, "design": 192, "confirmation": 192}
CACHES = {"train": TRAIN, "design": DESIGN_FEATURES}


def check(value, msg):
    if not value:
        raise ValueError(msg)


def locked(path, digest, *, lines=False):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == digest, f"Corrupt input {path.name}")
    return list(map(json.loads, raw.splitlines())) if lines else json.loads(raw)


def intersections(rows):
    sets = {}
    for name, panel in rows.items():
        check(len(panel) == SIZES[name], f"Wrong roster size {name}")
        sets[name] = {k: {row[k] for row in panel} for k in KEYS}
        for k, values in sets[name].items():
            check(all(isinstance(v, str) and v for v in values), f"Empty {k} in {name}")
            check(len(values) == len(panel), f"Repeated {k} within {name}")
    check(sets.keys() == SIZES.keys(), "Incomplete roster")
    results = {}
    for a, b in combinations(SIZES, 2):
        shared = {k: len(sets[a][k] & sets[b][k]) for k in KEYS}
        results[a + "/" + b] = shared
        if (a, b) == ("validation", "design"):
            check(shared["group_id"] == 1, "Known validation group overlap changed")
            matched = [r for r in rows[b] if r["group_id"] in sets[a]["group_id"]]
            check(len(matched) == 1 and matched[0]["visibility"] == "normal",
                  "Unexpected validation overlap")
            check(shared["object_id"] == 1 and not any(shared[k] for k in
                  ("view_id", "source_sha256", "rgb_sha256")), "Validation overlap must be object only")
        else:
            check(not any(shared.values()), f"Overlapping panels {a}/{b}, {shared}")
    return results


def selected_views(data, lock):
    ids = locked(data / "splits.json", lock["files"]["splits.json"])
    for role, pin in CACHES.items():
        metadata = locked(data.parent / "cache" / role / "index.json", pin)["metadata"]
        check(metadata["ids"] == ids[role] and metadata["role"] == role, f"S0 {role} cache mismatch")
    rows = {"train": [], "validation": []}
    wanted = {key: role for role in ("train", "design") for key in ids[role]}
    check(len(wanted) == SIZES["train"] + SIZES["validation"], "Invalid S0 split")
    digest = sha256()
    with (data / "catalog.jsonl").open("rb") as stream:
        for line in stream:
            digest.update(line)
            if not any(tag in line for tag in (b'"role": "train"', b'"role": "design"')):
                continue
            row = json.loads(line)
            role = wanted.pop(row["view_id"], None)
            if role is not None:
                check(row["role"] == role, "Training role mismatch")
                rows["validation" if role == "design" else role].append(row)
    check(not wanted and digest.hexdigest() == lock["files"]["catalog.jsonl"], "S0 catalog mismatch")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("review", "prelock", "calibration"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    base = RUNS / "E002/real-review"
    panel, spec, _, _ = review_inputs(base, args.review, args.prelock, args.calibration)
    data = Path(spec["data_lock"]["path"])
    lock = locked(data, spec["data_lock"]["sha256"])
    design = locked(DESIGN / "summary.json", spec["artifacts"]["design"]["sha256"])
    rows = selected_views(data.parent, lock)
    for name in ("design", "calibration"):
        f = name + "_images.jsonl"
        rows[name] = locked(DESIGN / f, design["files"][f], lines=True)
    rows["confirmation"] = list(panel.images.values())
    for name, records in rows.items():
        check({x["category"] for x in records} == set(lock["training_categories"]),
              f"Unexpected categories in {name}")
    assignments = [panel.selected("all", i, 48) for i in range(48)]
    check(all(len(part) == 4 for part in assignments) and
          Counter(v for part in assignments for v in part) == Counter(panel.roster), "Shard gap or duplicate")
    for name in panel.roster:
        panel.load(name)
    print(json.dumps(dict(sizes=SIZES, keys=KEYS, overlaps=intersections(rows), shards=len(assignments), caches=CACHES,
                          prelock=args.prelock, review=args.review, data_lock=spec["data_lock"]["sha256"],
                          design=spec["artifacts"]["design"]["sha256"], calibration=args.calibration,
                          script=sha256(Path(__file__).read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    main()

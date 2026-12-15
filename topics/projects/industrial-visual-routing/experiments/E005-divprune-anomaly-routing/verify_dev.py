"""Recompute KSDD2 AUROCs via positive-vs-negative counts and verify the frozen choice."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from protocol import GRID, TUNED, arms, hashfile, jobs, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--smoke", type=Path, required=True)
    args = parser.parse_args()
    frozen = args.dev / "result.json"
    sha = hashfile(frozen)
    require(sha == (args.dev / "result.sha256").read_text().split()[0] and
            not frozen.stat().st_mode & 0o222, "freeze not sealed")
    result = json.loads(frozen.read_bytes())
    require(result["banks"] == json.loads((args.smoke / "result.json").read_bytes())["banks"],
            "smoke and dev reference features differ")
    methods = list(arms("dev"))
    sources = {r["id"]: r for r in jobs("KSDD2", "dev")[1]}
    with gzip.open(args.smoke / "shards/000.jsonl.gz") as stream:
        control = {(x["id"], x["arm"]): x for x in map(json.loads, stream) if x["arm"] in methods}
    checked = 0
    counts = {m: ([], []) for m in methods}
    traces = {}
    for f in sorted((args.dev / "shards").glob("*.jsonl.gz")):
        require(hashfile(f) == result["shards"][f.name], "mismatched dev file")
        with gzip.open(f) as stream:
            for r in map(json.loads, stream):
                sid, arm = r["id"], r["arm"]
                sample = sources[sid]
                label = sample["gold"]
                score = r["yes"] - r["no"]
                require(score == r["s"] and r["gold"] == label and
                        r["image"] == sample["sha256"], "score or image")
                counts[arm][label].append(score)
                m = r["mapping"]
                require(m["grid"] == [[1, 48, 48]] and
                        r["layer_lengths"] == [len(m["input_ids"]) - 576 + r["k"]] * 28 and
                        r["kv_shape"][2] == r["layer_lengths"][0], "incorrect layer length")
                if arm == "AN":
                    traces[sid] = r["anomaly"]
                if r["method"] in ("ST", "DY"):
                    require(traces[sid] == r["anomaly"], "inconsistent normal bank score")
                previous = control.get((sid, arm))
                if previous is not None:
                    require(all(previous[k] == r[k] for k in previous if k not in ("phase", "protocol")),
                            f"smoke/dev divergence {sid} {arm}")
                    checked += 1
    require(len(traces) == 631 and checked == len(control) == 96, "incomplete dev checks")
    curves, direct, choices, eligible = {}, {}, {}, {}
    for arm, (neg, pos) in counts.items():
        require((len(neg), len(pos)) == (385, 246), "development denominator")
        p, n = np.array(pos)[:, None], np.array(neg)[None, :]
        direct[arm] = float(((p > n) + .5 * (p == n)).mean())
        require(direct[arm] == result["auroc"][arm], "AUROC mismatch")
    for m in TUNED:
        y = [direct["V"]] + [direct[f"{m}@{w:g}"] for w in GRID[1:]]
        curves[m] = y
        candidates = []
        for i, v in enumerate(y):
            if v + .005 + 1e-12 >= max(y):
                floor = min(y[max(0, i - 1)], v, y[min(len(y) - 1, i + 1)])
                candidates.append((floor, v, -GRID[i]))
        choices[m] = abs(max(candidates)[2])
        eligible[m] = [{"lambda": abs(w), "auroc": v, "local_floor": low} for low, v, w in candidates]
    require(choices == result["chosen"] and curves == result["curves"], "choice mismatch")
    verified = dict(sha256=sha, methods=len(methods), pairs_per_method=385 * 246, smoke_replays=checked,
                    auroc=direct, chosen=choices, eligible=eligible)
    with (args.dev / "verified.json").open("x") as fp:
        json.dump(verified, fp, sort_keys=True, indent=2, allow_nan=False)
    print(json.dumps(verified, indent=2))


if __name__ == "__main__":
    main()

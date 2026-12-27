"""D4a. Attribute deployment changes to variant rerouting and feature groups."""

import json

import numpy as np

from common import OUT, parent_file, read_jsonl, save
from synth.attribute import TARGETS, evaluate
from synth.proposal import VAR


def compare(run):
    meta = json.loads(parent_file(run, "settings.json").read_text())
    assert meta["seed"] == 32749
    pos = [i for i, x in enumerate(meta["ids"])]
    by_id = {}
    for p in meta["runs"]:
        for r in read_jsonl(parent_file(p, "teacher.jsonl")):
            by_id[r["id"], r["edit"]["t"]] = r
    lookup = [by_id[tuple(item)] for item in meta["ids"]]
    take = [i for i in pos if lookup[i]["part"] == "test"]
    subset = [lookup[i] for i in take]
    assert len(subset) == 96
    scores = np.array([[r["scores"][v] for v in VAR] for r in subset])
    out = {}
    for arm in TARGETS:
        actions = np.load(parent_file(run, arm + "-preds.npy"))[take] > 0
        stat = {}
        # The defect image's action is the frozen baseline for all three variants.
        for name, order in [
            ("frozen", [1, 1, 1]),
            ("light", [1, 1, 2]),
            ("base", [0, 1, 1]),
            ("all", [0, 1, 2]),
        ]:
            j = evaluate(actions[:, order], scores)
            stat[name] = dict(wins=int(sum(j > 0)), j=float(j.mean()))
        out[arm] = stat
    return meta.get("features", "all"), out


def main():
    runs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    out = dict(compare(r) for r in runs)
    assert set(out) == {"all", "rgb", "vision"}
    for name, obj in out.items():
        for arm, s in obj.items():
            print(name, arm, [k["wins"] for k in s.values()])
    save("summary.json", out)


if __name__ == "__main__":
    main()

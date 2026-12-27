"""AD02 aggregation, including exact overlap checks against AD01."""

import json

import numpy as np

from common import OUT, PRODUCTS, parent_file, product_rows, read_jsonl, save
from synth.intervene import summarize


def verify():
    parents = json.loads((OUT / "config.json").read_bytes())["parent_run_ids"]
    records, controls = [], {}
    sources = set()
    for run in parents:
        src = json.loads(parent_file(run, "source.json").read_bytes())
        if "synth/intervene.py" in src:
            sources.add(tuple(src[key] for key in ("engine.py", "synth/edits.py", "synth/intervene.py")))
            records.extend(read_jsonl(parent_file(run, "interventions.jsonl")))
        else:
            for obs in read_jsonl(parent_file(run, "triplets.jsonl")):
                key = obs["id"], obs["edit"]["template"]
                assert key not in controls
                controls[key] = obs
    assert len(sources) == 1
    observed = sorted((r["product"], r["id"], r["template"]) for r in records)
    expected = sorted(
        (p, row["id"], t)
        for p in PRODUCTS
        for row in product_rows(p, roles=("fit",))["fit"]
        for t in (0, 1, 4, 5)
    )
    assert observed == expected
    delta = []
    for r in records:
        if r["template"] > 1:
            continue
        orig = controls[r["id"], r["template"]]
        assert orig["edit"] == r["edit"]
        for variant in ("base", "defect", "light"):
            for arm in ("k144", "full", "k288", "swap", "mean"):
                s = orig["variants"][variant]["answers"][arm]["score"]
                delta.append(abs(r["scores"][variant][arm] - s))
    return records, dict(n=len(delta), max=max(delta), mismatch=sum(x != 0 for x in delta))


def table(records):
    summary = summarize(records)
    for label in ("light", "wide", "compact"):

        def j(arm):
            a, b, c = np.array([[r["scores"][v][arm] for v in ("base", "defect", label)] for r in records]).T
            return b - np.maximum(a, c)

        old = j("k144")
        for arm, obj in summary[label].items():
            new = j(arm)
            obj.update(rescue=int(((new > 0) & (old <= 0)).sum()), loss=int(((new <= 0) & (old > 0)).sum()))
        print(
            label,
            [summary[label][arm]["win"] for arm in ("k144", "mean", "local", "rest", "swap", "k288", "full")],
        )
    return summary


def main():
    records, compare = verify()
    summary = dict(duplicate_check=compare, matching={})
    print(compare)
    for method in ("defect", "light", "wide", "compact"):
        summary["matching"][method] = {
            k: float(np.mean([r["matching"][method][k] for r in records])) for k in ("pixels", "l1", "l2")
        }
    for p in PRODUCTS:
        summary[p] = {}
        for split, ts in [("original", (0, 1)), ("shifted", (4, 5))]:
            sub = [r for r in records if r["product"] == p and r["template"] in ts]
            print(p, split)
            summary[p][split] = table(sub)
    save("summary.json", summary)


if __name__ == "__main__":
    main()

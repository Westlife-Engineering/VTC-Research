"""POPE pressure arms and a dev control for length-dependent threshold crossings."""

from __future__ import annotations
from shared.evidence import *
from shared.public_stats import *
from itertools import combinations
from pathlib import Path
import sys


def public_pressure(run, dest):
    expected = prepared("POPE", "full")
    by = defaultdict(list)
    previous = {}
    for l, k in [("D", 576), ("C", 192), ("C64", 64)]:
        files = sorted((idrun("replay") / "attempt-01").glob(f"official-POPE-{k}-*.jsonl.gz"))
        data = aligned([r for f in files for r in raw_rows(f)], expected)
        if l == "C64":
            previous = {r["id"]: r for r in data}
        else:
            by[l] = data
    choices = defaultdict(lambda: defaultdict(list))
    for s, pairs in groups(run, "POPE"):
        x = pairs["C64"]
        ref = previous[s["id"]]
        assert x["mapping"]["input_hash"] == ref["input_hash"]
        assert all(
            ref[z] == x[z]
            for z in ("score", "final", "raw", "nt", "layer_lengths", "selected", "position_hash")
        )
        for l, r in pairs.items():
            choices[s["group_id"]][l].append((s["answer"], set(r["selected"]), int(r["score"])))
            by[l].append(
                {
                    k: r[k]
                    for k in ("id", "group_id", "image", "raw", "gold", "nt", "stop", "score", "final")
                }
            )
    pairs = [("FastV", "C"), ("C64", "C"), ("Q64", "C64"), ("V64", "C64"), ("Q64", "V64")]
    a, b, c, _ = summarize("POPE", expected, by, "D", pairs=pairs)
    for k, tab in [("pressure", a), ("paired", b), ("transitions", c)]:
        write(dest / (k + ".csv"), tab)
    entries = []
    for group, arms in choices.items():
        for l, r in arms.items():
            assert len(r) == 6
            js = [len(x & y) / len(x | y) for (_, x, v), (_, y, u) in combinations(r, 2)]
            entries.append(
                dict(
                    group=group,
                    arm=l,
                    jaccard=np.mean(js),
                    same=sum(t == 1 for t in js),
                    positives=sum(ans == "yes" for ans, *_ in r),
                    tp=sum(ans == "yes" and ok for ans, _, ok in r),
                    tn=sum(ans == "no" and ok for ans, _, ok in r),
                )
            )
    write(dest / "same_image.csv", entries)
    print("POPE identity and scores", len(previous), [(r["arm"], r["f1"]) for r in a])


def prefix_test(run, dest):
    dev = idrun("dev7b")
    summary = []
    for d in ("POPE", "TextVQA"):
        data = {}
        for j, path in tasks(run, d):
            rows = list(raw_rows(path))
            assert j["ids"] == [r["id"] for r in rows]
            for row in rows:
                assert row["id"] not in data and row["unchanged_when_zeroed"]
                data[row["id"]] = row
        grouped = defaultdict(list)
        for j, f in tasks(dev, d):
            for r in raw_rows(f):
                if r["arm"] == "C":
                    probe = data[r["id"]]
                    assert (
                        r["erc"] == probe["erc"] and r["mapping"]["input_hash"] == probe["input_hash"]
                    )
                    probe["selection"] = set(r["selected"])
                    grouped[r["group_id"]].append(probe)
        assert len(data) == len(prepared(d, "pilot"))
        for group, items in grouped.items():
            if len(items) < 2:
                continue
            for left, right in combinations(items, 2):
                for k in ["positions", "prefix", "common_shape", "erc_common"]:
                    assert left[k] == right[k], (d, k, group)
                changed = [
                    k
                    for k in ["norm", "q", "k", "v", "pre_output", "attn", "post_norm", "mlp", "hidden"]
                    if left["baseline"][k] != right["baseline"][k]
                ]
                same = left["original"] == right["original"]
                maxdiff = max(abs(a - b) for a, b in zip(left["erc"], right["erc"], strict=True))
                if same:
                    assert not changed and maxdiff == 0
                summary.append(
                    dict(
                        source=d,
                        group=group,
                        id1=left["id"],
                        id2=right["id"],
                        len1=left["original"],
                        len2=right["original"],
                        equal_length=same,
                        first_diff=changed[0] if changed else "none",
                        changed=len(changed),
                        max_erc=maxdiff,
                        changed_points=len(left["selection"] - right["selection"]),
                        equal_after_padding=True,
                        equal_after_zero=True,
                    )
                )
    write(dest / "prefix_pairs.csv", summary)
    print("prefix tests", Counter((x["source"], x["equal_length"], x["first_diff"]) for x in summary))


if __name__ == "__main__":
    output = Path(sys.argv[1])
    for run in parentruns():
        kind = load(run / "config.json").get("kind")
        if kind == "prefix":
            prefix_test(run, output)
        if kind == "pressure":
            public_pressure(run, output)

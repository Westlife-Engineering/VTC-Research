"""Timing samples fixed by identity and shape, independently of any prediction."""

from shared.jobs import *
from shared.statistics_utils import write
from collections import defaultdict, Counter
import numpy as np


def key(s):
    return shash("42|time|" + s["id"])


def item(s):
    return dict(
        source=s["source"],
        id=s["id"],
        group=s["group_id"],
        size=s["size"],
        bounds="portrait" if s["size"][1] > s["size"][0] else "landscape",
        category=s["category"],
        sha=s["sha256"],
        truth=s["gold"],
    )


def organize(rows):
    # Resolution buckets reduce run-to-run changes in CPU image costs.
    return [
        item(s)
        for s in sorted(
            rows,
            key=lambda s: (int(math.log2(math.prod(s["size"]))), s["size"][1] > s["size"][0], key(s)),
        )
    ]


def sample(rows, n):
    # Round-robin over categories within each source and label on defect images.
    buckets = defaultdict(list)
    seen = set()
    for s in sorted(rows, key=key):
        if s["group_id"] in seen:
            continue
        seen.add(s["group_id"])
        buckets[s["category"]].append(s)
    pool = []
    for k in sorted(buckets, key=shash):
        pool.extend((i, shash(k), s) for i, s in enumerate(buckets[k]))
    assert len(pool) >= n
    return [s for i, k, s in sorted(pool)[:n]]


def main():
    rows = {d: load(manifest(d)) for d in IND}
    real = {}
    iso = {}
    for part in ("reading", "defect"):
        warm = []
        timed = []
        iso_warm = []
        dev = []
        if part == "reading":
            for c in ("analog", "digital"):
                a = [
                    s
                    for s in rows["TRODO"]
                    if s["category"] == c
                    and s["gold"]
                    and s["group_id"] not in {v["group_id"] for v in warm + timed}
                ]
                b = sample([s for s in a if s["split"] == "test"], 55)
                timed += b[:50]
                warm += b[50:]
                v = sample([s for s in a if s["pilot"]], 29)
                dev += v[:24]
                iso_warm += v[24:]
        else:
            for d, need, nwarm in [("MVTec", 17, 2), ("VisA", 17, 2), ("KSDD2", 16, 1)]:
                for gold in (0, 1):
                    b = sample(
                        [s for s in rows[d] if s["gold"] == gold and s["split"] == "test"], need + nwarm
                    )
                    timed += b[:need]
                    warm += b[need:]
                for gold, n in [(0, 8), (1, 24)] if d == "KSDD2" else [(0, 8)]:
                    b = sample([s for s in rows[d] if s["gold"] == gold and s["pilot"]], n + 2)
                    dev += b[:n]
                    iso_warm += b[n:]
        assert len(timed) == len(set(s["group_id"] for s in timed)) == 100 and len(warm) == 10
        assert len(dev) == 48 and len({s["group_id"] for s in timed + warm + dev + iso_warm}) == len(
            timed + warm + dev + iso_warm
        )
        lst = organize(timed)
        # No outcome filtering. Pick one of the original 100 nearest the median area.
        fixed = sorted(lst, key=lambda x: (math.prod(x["size"]), shash(x["id"])))[49]
        real[part] = dict(warm=organize(warm), timed=lst, fixed=[fixed])
        iso[part] = dict(warm=organize(iso_warm), timed=[item(s) for s in dev])
        print(
            part,
            Counter((s["source"], s["gold"] if part == "defect" else s["category"]) for s in timed),
            fixed["id"],
        )
    out = R / "inputs/timing.json"
    atomic(out, dict(real=real, iso=iso, seed=42))
    print(digest(out))


if __name__ == "__main__":
    main()

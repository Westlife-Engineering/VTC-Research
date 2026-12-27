"""DOSE8. Retain full, disconnected, separated and continuous endpoint denominators."""

import numpy as np
from common import OUT, parent_file, save, expired
from scorecard import parents, read, table
from contrast.score import P
from evidence.verify import groups, mask_pixels
from dose.spot_plan import BASES, ARMS
from dose.regions import partition, distance_between, DEFS


def score(p, job, fair):
    rows = groups(p)[0][16:]
    with np.load(parent_file(job, p + ".npz")) as f:
        assert f["ids"].tolist() == [r["id"] for r in rows]
        data = {k: f[k] for k in f}
    with np.load(parent_file(fair, p + ".npz")) as f:
        tiny = f["tiny"]
        assert tiny.tolist() == [i for i, r in enumerate(rows) if r["label"] and r["tiny"]]
        check = {arm: f[key][0, :, 1] for arm, key in BASES.items()}
    details = []
    pairs = []
    records = []
    for i, r in enumerate(rows):
        expired()
        base = dict(
            product=p,
            id=r["id"],
            label=bool(r["label"]),
            tiny=bool(r["tiny"]),
            far=data["far"][i],
            early=data["early"][i],
            guard=data["guard"][i],
            gap=data["gap"][i],
        )
        report = data["supports"][i]
        if not r["label"]:
            for k, key in enumerate(ARMS):
                records.append(
                    dict(**base, arm=key, alert=data["alerts"][i, k], called=data["calls"][i, k])
                )
            continue
        y, x = mask_pixels(r["mask_path"], r["mask_sha256"])
        truth = np.sort(y.astype(np.int64) * 1024 + x)
        assert len(truth) == r["mask_pixels"]
        full = np.isin(report, truth).sum(1)
        for k, key in enumerate(ARMS):
            val = full[k] / len(truth)
            if key in BASES and r["tiny"]:
                assert val == check[key][np.searchsorted(tiny, i)]
            records.append(
                dict(
                    **base,
                    arm=key,
                    alert=data["alerts"][i, k],
                    called=data["calls"][i, k],
                    hit=int(full[k] > 0),
                    size=len(truth),
                    cover=val,
                    half=int(val >= 0.5)
                )
            )
        regions = partition(truth)
        for name, sub in regions.items():
            n = len(sub)
            entry = dict(
                **base,
                rule=name,
                size=len(truth),
                count=n,
                kept=sum(map(len, sub)),
                multi=n >= 2,
                large=False
            )
            if n >= 2:
                first, second = sub[:2]
                sep = distance_between(first, second)
                entry.update(
                    first=len(first),
                    second=len(second),
                    separation=sep,
                    large=sep > 100,
                    feasible=(len(first) + 1) // 2 + (len(second) + 1) // 2 <= 2048,
                )
                lookup = np.zeros(1024**2 + 1, np.int32)
                for slot, v in enumerate(sub, 1):
                    lookup[v] = slot
                count = np.stack([np.bincount(lookup[pt], minlength=n + 1)[1:] for pt in report])
                lengths = np.array([len(v) for v in sub])
                for k, key in enumerate(ARMS):
                    hits = count[k]
                    assert hits.sum() <= full[k] and (hits <= lengths).all()
                    pair = hits[:2]
                    fractions = hits / lengths
                    pairs.append(
                        dict(
                            **entry,
                            arm=key,
                            alert=data["alerts"][i, k],
                            one=pair[0],
                            two=pair[1],
                            either=bool(pair.sum()),
                            both=bool(pair.min()),
                            each=bool((2 * pair >= lengths[:2]).all()),
                            every=bool(hits.min()),
                            all_half=bool((2 * hits >= lengths).all()),
                            total=2 * full[k] >= len(truth),
                            mincover=fractions[:2].min(),
                            cover=full[k] / len(truth)
                        )
                    )
            details.append(entry)
    return records, details, pairs


def main():
    plan, fair = parents()[:2]
    assert read(fair)["source"] == read(plan)["coords"]
    records = []
    details = []
    pairs = []
    for p in P:
        a, b, c = score(p, plan, fair)
        records.extend(a)
        details.extend(b)
        pairs.extend(c)
        print(p, len(a), len(b), flush=True)
    assert len(records) == 506 * len(ARMS) and len(details) == 275 * len(DEFS)
    table("full.csv", records)
    table("regions.csv", details)
    table("cases.csv", pairs)
    save(
        "summary.json",
        dict(
            plan=plan,
            fair=fair,
            verified=True,
            rules=DEFS,
            methods=ARMS,
            counts=dict(queries=506, positives=275, micro=213),
            trials=len(pairs),
        ),
    )


if __name__ == "__main__":
    main()

"""DOSE5t. Verify exact single-board timings, matched winners and paired latency spread."""

from collections import defaultdict
import numpy as np
from common import parent_file, read_jsonl, save, sha
from accelerated.verify import exclusive
from evidence.verify import groups
from scorecard import parents, read, table
from timing import stat


def main():
    run = parents()[0]
    src = read(run)
    uuid, samples = exclusive(run)
    names = src["arms"]
    assert len(names) == 5 and src["warm"] == 10 and src["measured"] == 8
    logs = read_jsonl(parent_file(run, "latency.jsonl"))
    assert len(logs) == 6 * 5 * (10 + 8 * 2)
    dt = defaultdict(list)
    offset = 0
    rows = []
    with np.load(parent_file(src["score"], "scores.npz")) as truth:
        for i, p in enumerate(src["products"]):
            items, _, _, refs = groups(p)
            sel = sorted(range(16, len(items)), key=lambda k: sha(("DOSE5/18/" + items[k]["id"]).encode()))[
                :10
            ]
            meta = src["metadata"][p]
            assert [items[k]["id"] for k in sel] == meta["ids"]
            assert meta["refs"] == [v["id"] for v in refs]
            start = i % len(names)
            order = names[start:] + names[:start]
            for phase in ("warm", "forward", "reverse"):
                seq = list(range(10 if phase == "warm" else 8))
                if phase == "reverse":
                    seq.reverse()
                    order.reverse()
                for key in order:
                    x = np.stack([truth[f"{p}.{m}.{key}"] for m in src["reads"]], axis=-1)
                    times = []
                    for j in seq:
                        r = logs[offset]
                        offset += 1
                        ix = sel[j]
                        assert (r["product"], r["phase"], r["index"], r["id"], r["arm"]) == (
                            p,
                            phase,
                            j,
                            items[ix]["id"],
                            key,
                        )
                        assert x[ix].tolist() == r["score"] and x[:16].max(0).tolist() == r["cut"]
                        assert (x[ix] > x[:16].max(0)).tolist() == r["alert"]
                        assert r["ms"] > 0
                        if phase != "warm":
                            dt[key, items[ix]["id"]].append(r["ms"])
                            times.append(r["ms"])
                    if times:
                        rows.append(dict(product=p, phase=phase, arm=key, **stat(times)))
    total = []
    ids = [idx for key, idx in dt if key == names[0]]
    assert len(ids) == 48 and offset == len(logs)
    mats = {key: np.array([dt[key, idx] for idx in ids]) for key in names}
    for key, d in mats.items():
        assert d.shape == (48, 2)
        total.append(
            dict(
                arm=key,
                **stat(d.ravel()),
                first=d[:, 0].mean(),
                second=d[:, 1].mean(),
                speed_vs_raw=d.mean() / mats["natural"].mean(),
                cheaper_than_avgP=int((d.mean(1) < mats["avgP"].mean(1)).sum()),
            )
        )
    table("elapsed.csv", total)
    table("rounds.csv", rows)
    save(
        "summary.json",
        dict(run=run, uuid=uuid, samples=samples, measurements=480, warm=300, exact_scores=len(logs) * 3),
    )


if __name__ == "__main__":
    main()

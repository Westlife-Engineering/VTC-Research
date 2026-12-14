"""Compare the whole predetermined sensitivity ladder without selecting a replacement."""

from shared.evidence import *
from shared.public_stats import *
from itertools import combinations
from pathlib import Path
import sys


def scores(run):
    cfg = verify_config(run)
    d = "OCRBench"
    expected = prepared(d, "full")
    index = {s["id"]: i for i, s in enumerate(expected)}
    pairs = defaultdict(dict)
    for s, results in groups(run, d):
        i = index[s["id"]]
        for label, r in results.items():
            primary = ocr_scorer()(s, [r["raw"]])["ocrbench_accuracy"]["score"]
            m = r["mapping"]
            pairs[label][i] = dict(
                score=primary,
                selected=set(r["selected"]),
                input=m["input_hash"],
                vision=m["visual_hash"],
                ids=m["input_ids"],
                positions=m["position_hash"],
                answer=r["raw"],
                stop=r["stop"],
            )
    assert set(pairs) == set(R2) and all(len(x) == 1000 for x in pairs.values())
    return {l: [a[i] for i in range(1000)] for l, a in pairs.items()}


def main():
    dest = Path(sys.argv[1])
    runs = parentruns()
    expected = prepared("OCRBench", "full")
    w = weights(expected)
    z = w.sum(axis=1)
    matrices = {load(r / "config.json")["tag"]: scores(r) for r in runs}
    out = []
    for a, b in [("ocrstack", "ocr"), ("ocrvqa", "ocrstack"), ("ocrkit", "ocrvqa"), ("ocrkit", "ocr")]:
        if a not in matrices or b not in matrices:
            continue
        for l in R2:
            x, y = matrices[a][l], matrices[b][l]
            values = np.array([r["score"] for r in x])
            ref = np.array([r["score"] for r in y])
            err = ci((w @ (values - ref)) / z)
            overlap = np.array(
                [
                    len(r["selected"] & t["selected"]) / len(r["selected"] | t["selected"])
                    for r, t in zip(x, y, strict=True)
                ]
            )
            counts = {
                k + "_equal": sum(r[k] == t[k] for r, t in zip(x, y, strict=True))
                for k in ("ids", "input", "positions", "vision", "answer")
            }
            if a == "ocrstack":
                assert counts["ids_equal"] == counts["positions_equal"] == 1000
            if a == "ocrvqa":
                assert counts["vision_equal"] == counts["input_equal"] == 1000 and np.all(overlap == 1)
            if a == "ocrkit" and b == "ocrvqa":
                assert counts["ids_equal"] == counts["positions_equal"] == 1000
            out.append(
                dict(
                    variant=a,
                    reference=b,
                    arm=l,
                    **counts,
                    selection_equal=int((overlap == 1).sum()),
                    mean_jaccard=overlap.mean(),
                    new=values.sum(),
                    base=ref.sum(),
                    **transfer(ref, values),
                    **err,
                )
            )
    write(dest / "paired_changes.csv", out)
    print(len(out), "paired changes", flush=True)


if __name__ == "__main__":
    main()

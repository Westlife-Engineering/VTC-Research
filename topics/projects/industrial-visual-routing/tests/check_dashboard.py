"""Ephemeral fictitious numbers verify controls and local rendering only."""

import os
from dashboard import *
from shared.specs import spec, TIME7, TIME3


def example(scale, d):
    reading = d == "TRODO"
    rows = {}
    iso = load(R / "inputs/industrial-lock.json")["protocol"]["iso"]

    def labs():
        m = load(R / "inputs/industrial-lock.json")["matrices"]
        return m[scale]["test"]["labels"][d]

    order = (TIME7 + iso["timing"]) if scale == "7B" else TIME3
    for j, a in enumerate(labs()):
        out = dict(
            k=spec(a).k,
            n_input=spec(a).n,
            n=1752,
            score=0.68 + 0.007 * (j % 5),
            verified=1630,
            correct=1047,
            chars=8000,
            edits=111,
            cer=0.14,
            numeric=0.62,
            n_point=120,
            miss=73,
            shift=2,
            n_leading=310,
            leading_correct=130,
            valid=1300,
            low=0.65,
            high=0.745,
            pos=190,
            neg=1562,
            tp=56,
            fp=40,
            dense_fp=56,
            dense_tp=53,
            recall=0.16,
            fpr=0.08,
            ap=0.59,
            times={},
            parts={},
            effects={},
        )
        if a in order:
            for key in ["pooled"] if reading else ["pooled", d]:
                t = {"ids": 100 if key == "pooled" else 34}
                for axis in METRICS:
                    value = 1 if a == "D" else 0.8 + 0.03 * (j % 7)
                    t[axis] = {
                        axis: value,
                        "efficient_" + axis: int(j % 4 == 0),
                        axis + "_low": value - 0.02,
                        axis + "_high": value + 0.011,
                        axis + "_forward": value + 0.01,
                        axis + "_reverse": value - 0.01,
                        "by": "C" if j % 4 else "",
                    }
                out["times"][key] = t
        for name in READING if reading else DEFECT:
            out["parts"][name] = dict(
                n=100, groups=90, ok=72, gain=4, loss=15, coverage=0.38, zero=0.12
            )
        for b in {"C": ["D", "B", "L"], "Q": ["D", "N"], "D": []}.get(a, ["D"]):
            out["effects"][b] = dict(
                value=-0.053,
                low=-0.072,
                high=0.012,
                valid_reps=2000,
                primary=int(b != "D"),
                n=1630,
                loss=91,
                gain=39,
                both_right=1008,
                both_wrong=492,
            )
        rows[a] = out
    return rows


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    payload = dict(
        sets={m + d: example(m, d) for d in IND for m in ["7B", "3B"]},
        proofs={"fixture": {"run": "cpu-layout-only", "sha": "synthetic"}},
    )
    dest = out / "layout-only.html"
    render(payload, Path(os.environ["E4"]) / "compare.html", dest)
    print(browser(dest, out))

"""Freeze one available normal per MF product, using neither questions nor answers."""
from collections import Counter
from pathlib import Path

from common import save
from multitask.panel import panel, rgb
from multitask.release import SOURCES
from referencecodec.codec import ARMS, N, R, RESIDUAL, packet_size, width
from scorecard import parents, table


def product(r):
    return r["source"] + "/" + r["category"]


def registry(pid):
    rows = panel(pid)
    assert len({r["sha256"] for r in rows} & {r["reference_sha256"] for r in rows}) == 0
    norms = {}
    wrong = {}
    for src in SOURCES:
        products = sorted({product(r) for r in rows if r["source"] == src})
        assert len(products) > 1
        for i, k in enumerate(products):
            ref = min((r for r in rows if product(r) == k), key=lambda r:r["reference_sha256"])
            assert ref["reference_id"].split("/")[1] == ref["category"]
            norms[k] = ref
            wrong[k] = products[i - 1]
    return norms, wrong


def main():
    pid = parents()[0]
    rows = panel(pid)
    norms, wrong = registry(pid)
    counts = Counter(map(product, rows))
    by = []
    for k, ref in norms.items():
        assert rgb(ref, True).width > 0
        by.append(dict(product=k, n=counts[k], wrong=wrong[k],
                       bytes=Path(ref["reference"]).stat().st_size, sha256=ref["reference_sha256"]))
    table("bank.csv", by)
    budgets = []
    for d in (2048, 3584):
        for arm in ARMS[1:]:
            k = width(d)
            shared = 0 if arm == "solo" else 2*k*(d + (N if arm.endswith("add") else 0))
            used = 2*(N*k + RESIDUAL*(N+d)) if arm.endswith("basis") else 2*R*(N+d)
            budgets.append(dict(d=d, arm=arm, packet=packet_size(d), used=used, shared=shared,
                             amortized=packet_size(d) + shared*len(norms)/len(rows)))
    table("cost.csv", budgets)
    save("summary.json", dict(inputs=parents(), n=len(rows), docs=len(norms), wrong=wrong,
            refs={k:v["reference_sha256"] for k,v in norms.items()}, count=counts, costs=budgets))


if __name__ == "__main__":
    main()

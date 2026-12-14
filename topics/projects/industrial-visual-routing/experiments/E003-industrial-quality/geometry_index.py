"""Lossless native-cell and coarse-region coordinates for each industrial sample.

A Cartesian product of 1-D half-open intervals stores every cell, including
fractional padding. Qwen patch locations are combined 2 x 2 before this grid.
"""

from __future__ import annotations
import sys, math, hashlib
from shared.evidence import *
from shared.holdout import check_seal
from shared.statistics_utils import write
from analysis_core import verified_file
from collections import Counter


def axes(mapping):
    x, y = mapping["original"]
    l, t, r, b = mapping["crop"]
    dx, dy = mapping["pad"]
    w, h = mapping["canvas"]
    (grid,) = mapping["grid"]
    assert 0 <= l < r <= x and 0 <= t < b <= y and dx >= 0 and dy >= 0
    assert w >= dx + r - l and h >= dy + b - t
    assert grid[0] == 1 and grid[1] == grid[2] and not grid[1] % 2
    n = grid[1] // 2

    def edges(a, o, span, start, end):
        v = [j * span + (a - o) * n for j in range(n + 1)]
        clipped = [max(start * n, min(end * n, i)) for i in v]
        assert clipped[0] == start * n and clipped[-1] == end * n
        widths = [d - c for c, d in zip(clipped, clipped[1:])]
        assert sum(widths) == (end - start) * n and min(widths) >= 0
        return v, clipped, widths

    vx, cx, wx = edges(l, dx, w, l, r)
    vy, cy, wy = edges(t, dy, h, t, b)
    inside = [a * d for d in wy for a in wx]
    assert sum(inside) == n * n * (r - l) * (b - t)
    return dict(
        denominator=n,
        num_x=vx,
        num_y=vy,
        clipped_num_x=cx,
        clipped_num_y=cy,
        row_major=True,
        all_padding=sum(i == 0 for i in inside),
        partial_padding=sum(0 < i < w * h for i in inside),
        padding_area=1 - (r - l) * (b - t) / (w * h),
        side=28 * n,
    )


def direct(s, n):
    w, h = s["size"]
    m = dict(original=[w, h], crop=[0, 0, w, h], pad=[0, 0], canvas=[w, h], grid=[[1, n * 2, n * 2]])
    rec = axes(m)
    assert rec["all_padding"] == rec["partial_padding"] == 0 and rec["padding_area"] == 0
    return rec


def write_gz(path, records):
    import gzip

    used = set()
    with gzip.open(path, "wt", compresslevel=4) as fp:
        for row in records:
            key = (row["source"], row["id"], row.get("view"))
            assert key not in used
            used.add(key)
            fp.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n")
    assert sum(1 for _ in raw_rows(path)) == len(used)
    return len(used)


def industrial(d, lock):
    samples = reviewed_trodo(load(manifest(d))) if d == "TRODO" else load(manifest(d))
    matrix = lock["matrices"]["7B"]["test"]["labels"][d]
    sizes = sorted({spec(l).side // 28 for l in matrix})
    for s in samples:
        axes_native = {str(n): direct(s, n) for n in sizes}
        obj = {k: s[k] for k in ("source", "id", "group_id", "category", "split", "sha256", "size")}
        obj.update(axes=axes_native, question_id=s["id"], question=s["question"], prompt=s["prompt"])
        yield obj


def special(run, d):
    found = set()
    for task, path in tasks(run, d):
        for r in raw_rows(path):
            name = spec(r["arm"])
            view = name.geometry + str(name.side)
            key = (r["id"], view)
            if name.geometry == "direct" or key in found:
                continue
            found.add(key)
            raw = r["mapping"]
            yield dict(
                id=r["id"],
                source=d,
                group_id=r["group_id"],
                view=view,
                sha256=r["image"],
                wrong_id=raw.get("wrong_id"),
                axes=axes(raw),
            )


def main():
    dest = Path(sys.argv[1])
    lock = check_seal()
    dev, ocr = parentruns()
    assert verify_config(dev)["kind"] == "dev" and verify_config(ocr)["kind"] == "r2"
    table = []
    for d in IND:
        n = write_gz(dest / (d + ".jsonl.gz"), industrial(d, lock))
        assert n == len(load(manifest(d)))
        p = list(special(dev, d))
        count = write_gz(dest / (d + ".dev_views.jsonl.gz"), p)
        table.append(dict(source=d, full=n, other_views=count))
    p = list(special(ocr, "OCRBench"))
    count = write_gz(dest / "OCRBench.pad.jsonl.gz", p)
    assert count == 1000
    table.append(dict(source="OCRBench", full=0, other_views=count))
    edges = {str(g): [round(i * 24 / g) for i in range(g + 1)] for g in (5, 6, 8, 9)}
    atomic(
        dest / "coarse.json",
        dict(
            edges_on_24=edges,
            coordinate_order="x then y; intervals [a,b); index = y*n+x",
            denominator="native grid width n for each numerator array",
            coarse="9,8,5 for 192,128,64. 6 denotes M3 tiles.",
            views=table,
        ),
    )
    write(dest / "coordinates.csv", table)
    print(table, flush=True)


if __name__ == "__main__":
    main()

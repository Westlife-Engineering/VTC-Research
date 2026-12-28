"""DScale10. Loss weights for the locked DScale3-new steps 577–672, training data only."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import sys

from . import fit_training as fit, product_direction as pd, scale_fork as sf
from .locks import ROOT, REAL, digest, disk
from .records import new, stamp
from .score_io import check, unique_keys

PANEL = "scale_new_2304"
MANIFEST_SHA256 = "d5696f8f64b635c4aff9b0178cff3c516cd607a665d2842abcbff7935dc595b1"
TAIL_SHA256 = "23c202925e91909b1f0f79347054dec5e66341206ab61c906379b1078887f23a"
ORDER_SHA256 = "e4dc9d1aece5e907f839d9052e0f6f9aacc6a3aa7d4391f971df7736b3cfd373"
A_SHA256 = "4194d4846d8d661c56331fb8420be21820c5cecc81d28ea6006af9a67a1fa69e"
WEIGHT_SHA256 = {
    "soften": "129df471738b1c6115cfa156e2007a7d1eb4bb6913bcac63d15c49a6948dc597",
    "sharpen": "18ccfb36725339d3ebfc3a6188bf40858ffce1ec25b12122cfc1891b0e303c46",
}
# Zero-based positions in the 768-item tail. See records/TILT-WEIGHTS.md for the certificate.
ACTIVE = (
    4, 6, 8, 10, 11, 12, 30, 31, 43, 47, 49, 51, 53, 55, 66, 70,
    73, 77, 88, 94, 99, 103, 105, 108, 113, 117, 120, 124, 128, 132, 137, 142,
    146, 150, 157, 159, 161, 162, 166, 167, 185, 189, 203, 206, 209, 211, 226, 231,
    232, 235, 242, 246, 249, 254, 261, 263, 273, 279, 280, 284, 305, 306, 307, 309,
    310, 311, 313, 317, 321, 326, 330, 331, 333, 334, 347, 350, 354, 358, 362, 367,
    369, 372, 377, 379, 385, 387, 390, 391, 395, 399, 408, 412, 416, 421, 425, 429,
    456, 460, 473, 474, 477, 478, 483, 487, 489, 492, 497, 501, 512, 513, 516, 517,
    537, 538, 561, 562, 565, 567, 569, 573, 584, 590, 594, 598, 603, 607, 608, 614,
    626, 630, 635, 638, 643, 647, 651, 655, 659, 662, 667, 668, 675, 677, 681, 685,
    688, 692, 696, 700, 709, 711, 713, 715, 720, 721, 722, 725, 730, 733, 741, 742,
    755, 759, 763, 767,
)


def content(items):
    return sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def design():
    path = ROOT/"manifests"/(PANEL+".jsonl")
    check(path.resolve() == path, "training manifest path")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == MANIFEST_SHA256 == sf.SUFFIX[PANEL], "training manifest")
    lines = raw.splitlines(keepends=True)
    check(len(lines) == 2304 and sha256(b"".join(lines[1536:])).hexdigest() == TAIL_SHA256, "tail")
    rows = [json.loads(line, object_pairs_hook=unique_keys) for line in lines[1536:]]
    check(all(r["role"] == r["support_role"] == "train" for r in rows)
          and len({r["group_id"] for r in rows}) == 768, "training groups")
    order = [fit.presentation(r, 1536+j, 0, fit.ROUTES[j % 3]) for j, r in enumerate(rows)]
    check(content(order) == ORDER_SHA256, "training order")
    names = sorted({r["category"] for r in rows})
    high = dict(zip(names, pd.split(names), strict=True))
    groups = ["H" if high[r["category"]] else "L" for r in rows]
    states = [r["visibility"] for r in rows]
    a = [0]*768
    for i in ACTIVE:
        a[i] = -1 if (groups[i] == "H") == (states[i] == "visible") else 1
    check(content(a) == A_SHA256, "tilt direction")
    for b in range(0, 768, 8):
        block = states[b:b+8]
        check(Counter(block) == dict(visible=4, normal=2, invisible=2)
              and all(sum(a[b+i] for i, s in enumerate(block) if s == t) == 0 for t in set(block)),
              "batch or state balance")
    check(all(sum(a[j::3]) == 0 for j in range(3))
          and all(sum(v for g, v in zip(groups, a) if g == k) == 0 for k in ("H", "L")),
          "route or product group balance")
    return rows, groups, a


def weights(mode: str) -> tuple[float, ...]:
    """Multiply each item's mean of three losses before dividing by 8. Index 0 starts step 577."""
    check(mode in ("soften", "sharpen"), "tilt mode")
    _, _, a = design()
    slope = 0.75 if mode == "soften" else -0.75
    w = tuple(1.0+slope*v for v in a)
    check(content(w) == WEIGHT_SHA256[mode], "tilt weights")
    return w


def report(out):
    check(socket.gethostname() == "gpu41" and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
          and out.resolve() == out and out.parent == ROOT/"scores"
          and out.name.startswith("dscale10-weights-"), "CPU report directory")
    disk()
    rows, groups, a = design()
    arms = {m: weights(m) for m in WEIGHT_SHA256}
    states = [r["visibility"] for r in rows]
    products = [r["category"] for r in rows]
    refs = [r["support_view_ids"][0] for r in rows]

    def summary(indices):
        vis = [i for i in indices if states[i] == "visible"]
        z = dict(n=len(indices), visible=len(vis), normal=sum(states[i] == "normal" for i in indices),
                 active=sum(abs(a[i]) for i in indices), net=sum(a[i] for i in indices))
        for mode, w in arms.items():
            total = sum(w[i] for i in indices)
            z[mode+"_sum"] = total
            z[mode+"_visible"] = sum(w[i] for i in vis)
            z[mode+"_ess"] = total**2 / sum(w[i]**2 for i in indices)
        return z

    def by(keys):
        return {k: summary([i for i, v in enumerate(keys) if v == k]) for k in sorted(set(keys))}

    data = []
    for p, z in by(products).items():
        ids = [j for j, name in enumerate(products) if name == p]
        cameras = {}
        check(len({rows[i]["support_group_ids"][0] for i in ids}) == 1
              and len({refs[i] for i in ids}) == 5, "reference object")
        for k in ("C1", "C2", "C3", "C4", "C5"):
            sub = [i for i in ids if rows[i]["camera"] == k]
            check(len({refs[i] for i in sub}) == 1, "reference view")
            cameras["n_"+k] = len(sub)
            cameras["net_"+k] = sum(a[i] for i in sub)
        data.append(dict(product=p, group=groups[ids[0]], **z, **cameras))
    out.mkdir()
    path = out/"tilt_weights.csv"
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    receipt = dict(at=stamp(), host=socket.gethostname(), args=sys.argv, python=sys.version,
                   affinity=sorted(os.sched_getaffinity(0)), dataset_revision=REAL,
                   source_sha256=digest(__file__), manifest=MANIFEST_SHA256, tail=TAIL_SHA256,
                   order=ORDER_SHA256, mix=pd.MIX, plan=pd.PLAN, a=A_SHA256, weights=WEIGHT_SHA256,
                   products_sha256=digest(path), total=summary(range(768)), groups=by(groups),
                   batch_histogram=dict(Counter(sum(map(abs, a[i:i+8])) for i in range(0, 768, 8))),
                   route_state=by([fit.ROUTES[i % 3]+"_"+s for i, s in enumerate(states)]))
    new(out/"summary.json", receipt)
    print(out, digest(out/"summary.json"), receipt["products_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    report(parser.parse_args().out)

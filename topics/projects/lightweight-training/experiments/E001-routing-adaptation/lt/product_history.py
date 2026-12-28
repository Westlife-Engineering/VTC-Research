"""Post-hoc check of product exposure before the signed DScale3s divergence."""
import argparse
import csv
import os
from pathlib import Path
import sys

import numpy as np

from . import product_direction as pd, scale_ranking as sr, scale_fork as sf
from .locks import ROOT, disk, digest
from .records import EXP, new, stamp
from .score_io import check

SOURCE = "57f2e578bc360dda4bce6a3eedb6f6072e2be1221554942dc31b22a3c0e9af3d"


def train_groups(group):
    out = []
    keys = {sf.PREFIX:sf.fit.LOCKS[sf.PREFIX], **sf.SUFFIX}
    for panel, sha in keys.items():
        start = 0 if panel == sf.PREFIX else 384
        rows = sf.manifest(ROOT/"manifests"/(panel+".jsonl"), sha, 3072 if start == 0 else 2304)
        for i in range(0, len(rows), 768):
            batch = rows[i:i+768]
            part = [dict(panel=panel, start=start+i//8+1, stop=start+i//8+96, group=label)
                    for label in "HL"]
            for r in part:
                keep = [x for x in batch if group[x["category"]] == r["group"]]
                r.update(n=len(keep), **{s:sum(x["visibility"] == s for x in keep)
                                         for s in ("visible", "normal", "invisible")})
                check(r["n"] > 0 and r["n"] == r["visible"]+r["normal"]+r["invisible"], "held groups")
                r["share"] = r["visible"]/r["n"]
            check(sum(r["n"] for r in part) == 768 and sum(r["visible"] for r in part) == 384, "chunk")
            out.extend(part)
    return out


def direct(positive, negative):
    """Pairwise credits by ordered search, with no product matrix or resampling."""
    s = np.sort(negative)
    w = int(np.searchsorted(s, positive, side="left").sum())
    t = int(np.searchsorted(s, positive, side="right").sum()) - w
    n = len(positive)*len(negative)
    check(n and np.isfinite(s).all() and np.isfinite(positive).all(), "no support")
    return w, t, n


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    d = cli.parse_args().out
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and d.parent == ROOT/"scores" and
          d.name.startswith("dscale3s-history-") and d.resolve() == d and not d.exists(), "new CPU output")
    start = stamp()
    disk()
    path = EXP/"results/scale_xauc_direction.csv"
    check(digest(path) == SOURCE, "frozen directions")
    with path.open() as f:
        refs = {(r["arch"], r["arm"], int(r["step"]), r["negatives"], r["direction"]):r
                for r in csv.DictReader(f)}
    check(len(refs) == 144, "historical coverage")
    data, sources, rows = sr.prior.verified(sr.CHOICE, sr.RECHECK, sr.SHA)
    states, products = sr.panel(rows)
    names = sorted({r["category"] for r in rows})
    high = pd.split(names)
    training = train_groups(dict(zip(names, np.where(high, "H", "L"))))
    out = []
    for (arch, arm, step), v in data.items():
        score = np.asarray(v["vis_score"], dtype=float)
        for g in sr.NEGATIVES:
            neg = states != "visible" if g == "both" else states == g
            for a, b in pd.DIRECTIONS:
                left = score[(states == "visible") & (high[products] == (a == "H"))]
                right = score[neg & (high[products] == (b == "H"))]
                wins, ties, n = direct(left, right)
                if step != 384:
                    r = refs.pop((arch, arm, step, g, a+b))
                    check((wins, ties, n) == tuple(int(r[k]) for k in ("wins","ties","pairs")),
                          "directional replay")
                else:
                    check(arm == "original", "baseline identity")
                    out.append(dict(arch=arch, arm=arm, step=step, negatives=g, direction=a+b,
                                    pairs=n, wins=wins, ties=ties, auroc=(wins+.5*ties)/n))
    check(not refs and len(out) == 24, "recalculation incomplete")
    d.mkdir()
    sr.fc.save(d, "sources", sources)
    check(digest(d/"sources.csv") == digest(sr.RECHECK/"sources.csv"), "parent replay")
    sr.fc.save(d, "training", training)
    sr.fc.save(d, "baseline", out)
    new(d/"summary.json", dict(command=sys.orig_argv, start=start, end=stamp(), gpu_hours=0,
        code=digest(__file__), direction=digest(pd.__file__), recheck=sr.SHA, split=pd.MIX,
        parent=SOURCE, suffix=sf.SUFFIX, prefix=sf.fit.LOCKS[sf.PREFIX],
        outputs={f.name:digest(f) for f in d.iterdir()}))
    print(d, digest(d/"summary.json"))


if __name__ == "__main__":
    main()

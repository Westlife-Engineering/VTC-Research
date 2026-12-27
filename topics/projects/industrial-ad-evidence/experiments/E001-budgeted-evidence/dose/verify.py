"""DOSE1. Check sequence logic by exhaustion and fixed-area hits by dense counting."""

from itertools import product
import numpy as np
from common import save
from dose.score import PHASES, DOSES, WIDTH, location, check, measure, flags, state
from scorecard import parents, table


def main():
    seq = np.array(list(product([False, True], repeat=len(DOSES))))
    v = state(seq)
    for i, r in enumerate(seq):
        good = [j for j in range(len(r)) if np.all(r[j:])]
        assert bool(v["persistent"][i]) == bool(good) and len(good) == v["streak"][i]
        assert bool(v["nonmono"][i]) == any(
            r[j] and not r[k] for j in range(len(r)) for k in range(j + 1, len(r))
        )
    shape_checks = 0
    for ph in PHASES:
        for n in (20, 28, 48, 56):
            axis = np.arange(1024)
            for j in (0, 1, n // 2, n - 1):
                ids = np.array([n * j + j])
                xx = np.column_stack([axis, axis])[None]
                yy = xx.copy()
                center = int((j + 0.5) * 1024 / n)
                xx[:, :, 0] = min(max(0, center - ph[1]), 1023)
                yy[:, :, 1] = min(max(0, center - ph[0]), 1023)
                hits = []
                for points in (xx, yy):
                    h = location(np.repeat(ids, len(axis)), n, points.transpose(1, 0, 2), ph)
                    hits.append(int(h.sum()))
                assert np.prod(hits) == WIDTH**2
                shape_checks += 1
    job = parents()[0]
    cfg, edits = check(job)
    report = []
    for ph in range(2):
        for side in cfg["sides"]:
            obs = measure(job, side, ph, edits, len(cfg["base"]))
            for m in (0, 1):
                f = flags(obs, m)
                strict = f["strict"]
                v = state(strict)
                report.append(
                    dict(
                        phase=ph,
                        side=side,
                        shape=m,
                        base=int((obs["base"] > obs["cut"]).sum()),
                        ctrl=int((obs["score"][:, :, :, 2] > obs["cut"]).sum()),
                        success=int(strict.sum()),
                        localized=int(f["localized"].sum()),
                        persistent=int(v["persistent"].sum()),
                        nonmono=int(v["nonmono"].sum()),
                    )
                )
    table("audit.csv", report)
    save("summary.json", dict(source=job, boolean_count=len(seq), areas=shape_checks, n=len(edits)))


if __name__ == "__main__":
    main()

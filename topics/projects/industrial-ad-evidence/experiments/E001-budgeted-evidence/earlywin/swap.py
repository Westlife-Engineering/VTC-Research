"""K18. Selection attribution by fit-only static candidates and same-role cyclic swaps."""

import argparse
import csv
import numpy as np
import torch
from accelerated.front import Layout
from common import OUT, expired, parent_file, save, sha
from contrast.standalone import VisualOnly
from earlywin.cached import Cached
from earlywin.core import PRODUCTS6, population
from earlywin.measure import ARMS as K02_ARMS
from earlywin.score import collect
from roles.data import load_rgb
from scorecard import parents, read, table

ARMS = ("own", "average", "frequency", "shift1", "shift5", "shift11", "residual")


def shifts(rows, offset):
    assert 0 < offset < 16
    index = np.arange(len(rows))
    for role in ("trainfit", "dev"):
        order = [i for i, r in enumerate(rows) if r["role"] == role]
        if order:
            order.sort(key=lambda i: sha(("K18/42/" + rows[i]["id"]).encode()))
            index[order] = np.roll(order, offset)
    assert (index != np.arange(len(index))).all()
    assert np.array_equal(np.sort(index), np.arange(len(index)))
    return index


def variants(rows, mean, choice):
    n = len(rows)
    avg = mean[:16].astype(float).mean(0)
    freq = choice[:16].astype(float).mean(0)
    return dict(
        own=mean,
        average=np.broadcast_to(avg, (n, 16)),
        frequency=np.broadcast_to(freq, (n, 16)),
        shift1=mean[shifts(rows, 1)],
        shift5=mean[shifts(rows, 5)],
        shift11=mean[shifts(rows, 11)],
        residual=mean.astype(float) - avg,
    )


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    pilot = ap.parse_args().pilot
    k15, source = parents()[:2]
    cfg = read(k15)
    checks15 = {r["id"]: r["sha"] for r in csv.DictReader(parent_file(k15, "checks.csv").open())}
    layout = Layout(VisualOnly(source, "7B"), 392)
    records = []
    for p in (("bottle_cap",) if pilot else PRODUCTS6):
        refs, rows = population(p)
        job = cfg["index"][p]
        _, _, _, selected, _ = collect(job)
        with np.load(parent_file(job, "observations.npz")) as f:
            mean = f["mean"]
            choice = f["chosen"][:, K02_ARMS.index("mean")]
        saved = np.load(parent_file(k15, p + ".npy"))
        assert all(sha(v.tobytes()) == checks15[r["id"]] for v, r in zip(saved, rows, strict=True))
        n = 16 if pilot else len(rows)
        values = variants(rows[:n], mean[:n], choice[:n])
        service = Cached(layout, list(map(load_rgb, refs)), depths=(23,))
        maps = []
        for i, row in enumerate(rows[:n]):
            expired()
            im = load_rgb(row)
            result = []
            for arm in ARMS:
                v = torch.tensor(values[arm][i], device=layout.e.device)
                service.fixed = service.model.win.pick(v, "half")
                out, sel = service.run(im, "fixed_cache_both")
                result.append(out[0])
            x = torch.stack(result).cpu().numpy()
            np.testing.assert_array_equal(x[0], saved[i, cfg["arms"].index("mean_cache_both"), 2])
            assert np.isfinite(x).all()
            records.append(dict(id=row["id"], sha=sha(x.tobytes())))
            maps.append(x)
        maps = np.stack(maps)
        for delta in (1, 5, 11):
            ix = shifts(rows[:n], delta)
            assert np.array_equal(maps[:, ARMS.index(f"shift{delta}")] > -1e3, selected["mean"][ix])
        np.save(OUT / (p + ".npy"), maps)
        print(p, n, flush=True)
        del service
    table("checks.csv", records)
    save("summary.json", dict(index=cfg["index"], arms=ARMS, n=len(records), pilot=pilot))


if __name__ == "__main__":
    main()

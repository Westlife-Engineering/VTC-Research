"""K06. Exact RGB dictionary. Distinguish bit keys from near-zero float scores."""

import argparse
import csv
import torch
import numpy as np
from accelerated.front import Layout
from common import expired, save, parent_file
from contrast.standalone import VisualOnly
from earlywin.core import Early, population, PRODUCTS6, DEPTHS, SIZES
from earlywin.pilot import original
from roles.data import load_rgb
from scorecard import parents, table
from vision.analyze import reduce


def rgb(layout):
    x = layout.rgb.reshape(14, 28, 14, 28, 3).permute(0, 2, 1, 3, 4).reshape(196, -1)
    return x.index_select(0, layout.order).view(784, -1)


def exact(keys, x, win):
    # Reinterpret FP16 in particular to distinguish signed zeros.
    if x.dtype == torch.float16:
        x = x.view(torch.int16)
        keys = keys.view(torch.int16)
    bad = (keys != x).any(-1)
    return ~(bad[:, None, :] & win.mask[None]).any(-1)


class Replay:
    def __init__(self, layout, images, depths=DEPTHS, diagnose=False):
        self.model = Early(layout, images, depths)
        self.layout = layout
        self.win = self.model.win
        colors = []
        patches = []
        for im in images:
            state = layout.begin(im)
            colors.append(rgb(layout))
            if diagnose:
                patches.append(state.x)
        self.keys = torch.stack(colors)
        if diagnose:
            self.x = torch.stack(patches)
        else:
            del self.model.patches

    def restore(self, st, matches):
        w = self.win
        hit = matches.any(0)
        ix = torch.nonzero(~hit[w.labels]).flatten()
        if len(ix) == 784:
            return self.layout.advance(st, 7), 784
        donor = matches.long().argmax(0)
        if len(ix):
            selected = w.labels.index_select(0, ix)
            w.plans["live"] = selected[None, :, None] == selected[None, None, :]
            return self.model.resume(st, ix, donor, "live"), len(ix)
        return (
            self.layout.resume(
                self.model.cache.flatten(0, 1).index_select(0, donor[w.labels] * 784 + w.all), 7
            ),
            0,
        )

    def run(self, im, mode):
        st = self.layout.begin(im)
        if mode == "full":
            return self.layout.advance(st, 7), 784
        matches = exact(self.keys, rgb(self.layout), self.win)
        return self.restore(st, matches)

    def audit(self, im, expected):
        layout = self.layout
        st = layout.begin(im)
        matches = exact(self.keys, rgb(layout), self.win)
        patch = exact(self.x, st.x, self.win)
        assert not (matches & ~patch).any()
        code = "".join(str(int(v)) for v in matches.any(0).tolist())
        assert code == expected
        donor, peak, mean = self.model.propose(st)
        full = layout.advance(layout.resume(st.x, 0), 7)
        b7 = exact(self.model.cache, full.x, self.win)
        assert not (patch & ~b7).any()
        restored, n = self.restore(st, matches)
        sel = (~matches.any(0))[self.win.labels]
        assert sel.sum() == n
        err = (restored.x - full.x).abs()
        assert not (err[~sel] > 0).any()
        hit = matches.any(0)
        inferred = matches.gather(0, donor[None])[0]
        return (
            dict(
                n=n,
                pattern=code,
                matched=int(hit.sum()),
                multi=int((matches.sum(0) > 1).sum()),
                pairs=int(matches.sum()),
                extra_patch_pairs=int((patch & ~matches).sum()),
                extra_patch=int((patch.any(0) & ~hit).sum()),
                extra_b7=int((b7.any(0) & ~hit).sum()),
                false_near=int(((mean.abs() <= 1e-6) & ~hit).sum()),
                wrong_nearest=int((hit & ~inferred).sum()),
                max7=float(err.max()),
            ),
            self.model.finish(restored).cpu().numpy(),
        )


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    root, weights, k5 = parents()[:3]
    e = VisualOnly(weights, "7B")
    layout = Layout(e, 392)
    matched = {r["id"]: r["matched"] for r in csv.DictReader(parent_file(k5, "samples.csv").open())}
    checks = []
    reports = []
    for p in (("audiojack",) if args.pilot else PRODUCTS6):
        refs, rows = population(p)
        expected = original(root, p, refs, rows)
        replay = Replay(layout, list(map(load_rgb, refs)), diagnose=True)
        scores = []
        for i, r in enumerate(rows):
            expired()
            record, actual = replay.audit(load_rgb(r), matched[r["id"]])
            assert np.isfinite(actual).all()
            scores.append(reduce(actual, 2))
            err = np.abs(actual - expected[i]).max(1)
            record.update(product=p, id=r["id"], role=r["role"])
            for j, k in enumerate(DEPTHS):
                record["max" + str(k)] = float(err[j])
                record["score" + str(k)] = float(scores[-1][j])
            checks.append(record)
        scores = np.stack(scores)
        full = reduce(expected, 2)
        for j, k in enumerate(DEPTHS):
            z = scores[:, j]
            x = full[:, j]
            dev = z[16:]
            truth = x[16:]
            reports.append(
                dict(
                    product=p,
                    depth=k,
                    changed=int((dev != truth).sum()),
                    alert_flips=int(((dev > z[:16].max()) != (truth > x[:16].max())).sum()),
                    fixed_flips=int(((dev > x[:16].max()) != (truth > x[:16].max())).sum()),
                    max_score=float(abs(dev - truth).max()),
                    mean_score=float(abs(dev - truth).mean()),
                )
            )
        print(p, reports[-1], flush=True)
        del replay
    table("samples.csv", checks)
    table("report.csv", reports)
    save(
        "summary.json",
        dict(
            n=len(checks),
            scores=reports,
            key="same product, 392 bicubic RGB bytes, absolute window and original reference order; first exact match",
            pilot=args.pilot,
        ),
    )


if __name__ == "__main__":
    main()

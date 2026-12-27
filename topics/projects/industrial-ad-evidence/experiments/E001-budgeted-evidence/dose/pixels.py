"""DOSE2: validate physical overlap, preprocessor-induced differences and support."""

from PIL import Image
import numpy as np
from common import save, expired
from dose.edit import PHASES, SHAPES, SITES, build, translate
from roles.data import load_rgb
from scorecard import table, parents
from susceptibility.design import population


def resize(im, side):
    return np.asarray(im.resize((side, side), Image.Resampling.BICUBIC), dtype=np.int16)


def check(im):
    moved = translate(im, PHASES[1])
    assert PHASES[1] == (7, -7)
    assert np.array_equal(np.asarray(im)[7:, :-7], np.asarray(moved)[:-7, 7:])
    return im, moved


def main():
    records = []
    p = "bottle_cap"
    refs, stats, base = population(p)
    sides = (392, 672)
    count = 0
    hist = 0
    for group, rows in (("extra", refs), ("trainfit", stats), ("fit", base)):
        for i, row in enumerate(rows):
            expired()
            im = load_rgb(row)
            original = check(im)
            count += 1
            if group != "fit":
                continue
            low = {(ph, n): resize(obj, n) for ph, obj in enumerate(original) for n in sides}
            for site in range(len(SITES)):
                for meta, variants in build(im, i, site):
                    multiset = []
                    for label, v, xy in zip(SHAPES, variants, meta["coords"], strict=True):
                        a = np.asarray(xy)
                        y, x = a.T
                        dv = np.asarray(v)[y, x].astype(int) - np.asarray(im)[y, x]
                        assert np.array_equal(np.square(dv).sum(), round(meta["l2"] ** 2))
                        multiset.append(dv[np.lexsort(dv.T)])
                        for ph, obj in enumerate(check(v)):
                            for side in sides:
                                diff = resize(obj, side) - low[ph, side]
                                adjusted = np.sqrt(np.sum(diff.astype(float) ** 2)) * 1024 / side
                                records.append(
                                    dict(
                                        series="pilot" if i < 8 else "repeat",
                                        i=i,
                                        site=site,
                                        dose=meta["dose"],
                                        shape=label,
                                        phase=ph,
                                        side=side,
                                        ratio=adjusted / meta["l2"],
                                        adjusted=adjusted,
                                        original=meta["l2"],
                                        peak=np.abs(diff).max(),
                                        area=(diff != 0).any(2).sum(),
                                    )
                                )
                        count += 1
                    assert all(np.array_equal(m, multiset[0]) for m in multiset)
                    hist += 1
    table("pixels.csv", records)
    summary = []
    for series in ("pilot", "repeat"):
        for phase in (0, 1):
            for side in sides:
                v = [
                    r for r in records if r["series"] == series and r["phase"] == phase and r["side"] == side
                ]
                for key in ("line", "arc"):

                    def vals(k):
                        return np.array([r["ratio"] for r in v if r["shape"] == k])

                    x = vals(key)
                    y = vals("compact")
                    summary.append(
                        dict(
                            series=series,
                            phase=phase,
                            side=side,
                            shape=key,
                            n=len(x),
                            mean=x.mean(),
                            control=y.mean(),
                            smaller=(x < y).sum(),
                            larger=(x > y).sum(),
                            relative=x.sum() / y.sum(),
                        )
                    )
    table("summary.csv", summary)
    save("summary.json", dict(source=parents()[0], n=count, hist=hist, overlap_bytes=count * 1017**2 * 3))


if __name__ == "__main__":
    main()

"""K05. RGB equality is evaluated *after* resampling, before any feature extraction."""

from PIL import Image
import numpy as np
from common import save, expired
from earlywin.core import SIZES, PRODUCTS6, population, grid_labels
from evidence.verify import mask_cells
from roles.data import load_rgb
from scorecard import table


def pixels(im):
    arr = np.array(im.resize((392, 392), Image.Resampling.BICUBIC))
    grid = arr.reshape(14, 28, 14, 28, 3).transpose(0, 2, 1, 3, 4).reshape(196, 28, 28, 3)
    return [grid[grid_labels() == w].reshape(-1, 3) for w in range(16)]


def main():
    records = []
    product = []
    stats = []
    for p in PRODUCTS6:
        refs, rows = population(p)
        windows = [pixels(load_rgb(r)) for r in refs]
        code = [{x[w].tobytes() for x in windows} for w in range(16)]
        exact = []
        black = []
        flat = []
        for r in rows:
            expired()
            grid = pixels(load_rgb(r))
            exact.append([x.tobytes() in c for x, c in zip(grid, code, strict=True)])
            black.append([not x.any() for x in grid])
            flat.append([np.all(x.max(axis=0) == x.min(axis=0)) for x in grid])
            records.append(
                dict(
                    product=p,
                    id=r["id"],
                    matched="".join(str(int(i)) for i in exact[-1]),
                    black="".join(str(int(i)) for i in black[-1]),
                    flat="".join(str(int(i)) for i in flat[-1]),
                )
            )
        match = np.asarray(exact)
        dev = match[16:]
        tiny = np.array([r["tiny"] for r in rows], bool)
        masks = mask_cells([r for r in rows if r["tiny"]], 14)
        outer = np.asarray(SIZES) < 64
        covered = np.stack([(masks[:, grid_labels() == w] > 0).any(1) for w in range(16)], 1)
        black = np.asarray(black)
        flat = np.asarray(flat)
        stable = match[:16].all(0)
        n = np.array(SIZES)
        rec = dict(
            product=p,
            dev=len(dev),
            tiny=int(tiny.sum()),
            mean_matches=float((dev @ n).mean()),
            exact_edge=int(dev[:, outer].all(1).sum()),
            black_edge=int(black[16:, outer].all(1).sum()),
            flat_edge=int(flat[16:, outer].all(1).sum()),
            fit_policy_saved=int(stable @ n),
            fit_policy_errors=int((~dev[:, stable]).any(1).sum()),
            edge_defect=int(covered[:, outer].any(1).sum()),
            all_defect_omit=int((~(covered & ~match[tiny]).any(1)).sum()),
        )
        product.append(rec)
        print(rec, flush=True)
        for j in range(16):
            stats.append(
                dict(
                    product=p,
                    window=j,
                    length=SIZES[j],
                    templates=len(code[j]),
                    fit=int(match[:16, j].sum()),
                    dev=int(dev[:, j].sum()),
                    black=int(black[16:, j].sum()),
                    flat=int(flat[16:, j].sum()),
                    tiny=int(covered[:, j].sum()),
                )
            )
    table("samples.csv", records)
    table("windows.csv", stats)
    table("products.csv", product)
    save("summary.json", dict(products=product))


if __name__ == "__main__":
    main()

"""DOSE3. Synthetic invariant and moving-cutoff tests, all positions and sizes."""

import numpy as np
from common import save
from dose.geometry import SIDES
from dose.probe import box_hit
from dose.transport import correspondence, transfer, responses, contrast, PATH_MOVES, decompose


def main():
    coords = np.random.default_rng(6).integers(256, 768, (16, 4, 6, 64, 2))
    rng = np.random.default_rng(5)
    ncases = 0
    for side in SIDES:
        n = side // 14
        x = rng.random((800, n * n), dtype=np.float32)
        for name in PATH_MOVES:
            a, b = correspondence(name, side)
            y = transfer(x, a, b)
            check = responses(x, y, side, name, coords)
            for i, j in ((1, 3), (2, 4)):
                for key in ("fit", "base", "y", "c", "point", "first"):
                    np.testing.assert_array_equal(check[i][key], check[j][key])
            central = contrast(x, y, side, name)
            assert all(r["change_mae"] == 0 and r["n"] == r["same"] for r in central)
            pts = rng.integers(0, 1024, (len(a), 32, 2))
            np.testing.assert_array_equal(box_hit(a, side, "raw", pts), box_hit(b, side, name, pts))
            ncases += len(a)
    for values in rng.normal(size=(100, 6)):
        decompose(values)
    save("summary.json", dict(exact_positions=ncases, verified=True))


if __name__ == "__main__":
    main()

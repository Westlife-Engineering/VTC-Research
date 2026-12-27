"""NORMAL1a. Check transfer to finite query motion on normal pieces."""

import numpy as np
import torch
from common import OUT, expired, save
from contrast.score import P
from normal.geometry import Setup, DIAG, encode, solve
from scorecard import read, parents, table
from smalltower.encoder import Small


def test():
    from scipy.optimize import minimize

    rng = np.random.default_rng(321)
    j = rng.normal(size=(48, 9, 2))
    x = rng.normal(size=(48, 9)) * rng.uniform(0.1, 5, size=(48, 1))
    a, b, m = solve(torch.from_numpy(x), torch.from_numpy(j))
    errors = []
    for y, t, c, d in zip(x, j, a.numpy(), b.numpy(), strict=True):
        fn = lambda v: np.square(y - t @ v).sum()
        v = np.linalg.lstsq(t, y, rcond=None)[0]
        errors.append(abs(np.dot(y, y) - fn(v) - c))
        solution = minimize(
            fn,
            [0.0, 0.0],
            method="SLSQP",
            constraints={"type": "ineq", "fun": lambda u: 1 - np.array(DIAG) @ u},
            options={"ftol": 1e-10, "maxiter": 500},
        )
        assert np.abs(solution.x).sum() < 1 + 1e-6
        errors.append(abs(np.dot(y, y) - solution.fun - d))
    assert max(errors) < 1e-6
    return max(errors)


@torch.inference_mode()
def main():
    probe, curves = parents()[:2]
    err = test()
    net = Small(read(probe)["asset"])
    stats = []
    info = {}
    for p in P:
        s = Setup(net, p, curves, True)
        info[p] = s.diag
        logs = []
        for i, row in enumerate(s.rows):
            px, q, score, ix = s.item(i)
            for dx, dy in DIAG:
                motion = encode(net, px, (dx, dy)) - q
                power = motion.double().square().sum(-1)
                top = torch.topk(score, 8).indices
                for k, bank in s.bases.items():
                    j = bank[ix]
                    free, box, outer = solve(motion, j)
                    projection = (j[:, :, 0] * dx + j[:, :, 1] * dy) * 0.5
                    gain = power - (motion - projection).double().square().sum(-1)
                    logs.append(
                        dict(
                            i=i,
                            dx=dx,
                            dy=dy,
                            name=k,
                            energy=float(power.sum()),
                            free=float(free.sum() / power.sum()),
                            bounded=float(box.sum() / power.sum()),
                            motion=float(gain.sum() / power.sum()),
                            outside=float(outer.double().mean()),
                            top=float(box[top].sum() / power[top].sum()),
                        )
                    )
        table(p + ".csv", logs)
        for name in s.bases:
            part = [r for r in logs if r["name"] == name]
            stats.append(
                dict(
                    product=p,
                    arm=name,
                    **{
                        k: float(np.mean([r[k] for r in part]))
                        for k in ("energy", "free", "bounded", "motion", "outside", "top")
                    }
                )
            )
        print(p, stats[-4], flush=True)
    table("checks.csv", stats)
    save(
        "summary.json",
        dict(probe=probe, curves=curves, max_test_error=err, diagnostics=info, n=96, queries=384),
    )


if __name__ == "__main__":
    main()

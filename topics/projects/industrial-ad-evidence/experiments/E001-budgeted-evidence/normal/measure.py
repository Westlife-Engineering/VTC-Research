"""NORMAL1b. Match each query once, then compare tangent and discrete reductions."""

import numpy as np
import torch
from common import OUT, save
from contrast.score import P
from normal.geometry import Setup, solve
from scorecard import read, parents, table
from smalltower.encoder import Small, digest


@torch.inference_mode()
def main():
    fit = parents()[0]
    design = read(fit)
    model = Small(read(design["probe"])["asset"])
    total = 0
    checks = []
    for p in P:
        s = Setup(model, p, design["curves"])
        total += len(s.rows)
        maps = {}
        matches = []
        for i, row in enumerate(s.rows):
            px, q, score, ix = s.item(i)
            e = q - s.bank[ix]
            base = e.double().square().sum(-1) / 2.0
            err = (base - score).abs().max()
            assert err < 2.0e-6
            v = dict(raw=score)
            for name, bank in s.bases.items():
                free, bounded, outer = solve(e, bank[ix])
                v[name] = (score - 0.5 * bounded).float()
                if name == "geom":
                    v["unbounded"] = (score - 0.5 * free).float()
                    outside = float(outer.double().mean())
                    j = bank[ix]
                    linear = torch.stack(
                        [
                            score,
                            *[
                                (
                                    score
                                    - 0.5 * ((e.double() * d).sum(-1).abs() * 2 - d.double().square().sum(-1))
                                ).float()
                                for d in j.unbind(-1)
                            ],
                        ]
                    )
                    v["ends"] = linear.amin(0)
                    assert torch.all(v["geom"] <= v["ends"] + 1e-6)
            # Query exactly the same 4 perturbations, at original anchor or anywhere.
            real = []
            global_aug = []
            for shifted in s.aug[1:]:
                allscores = 1 - q @ shifted.T
                real.append(allscores.gather(1, ix[:, None])[:, 0])
                global_aug.append(allscores.amin(1))
            v["direct"] = torch.stack([score, *real]).amin(0)
            v["expanded"] = torch.stack([score, *global_aug]).amin(0)
            assert torch.all(v["expanded"] <= v["direct"])
            z = torch.stack(list(v.values()))
            assert torch.isfinite(z).all() and z.min() >= -2e-6 and torch.all(z <= score + 1e-6)
            for name, d in v.items():
                maps.setdefault(name, []).append(d.cpu().numpy())
            matches.append(ix.cpu().numpy())
            checks.append(dict(product=p, i=i, err=float(err), outside=outside))
            if i % 75 == 0:
                print(p, i, flush=True)
        np.savez_compressed(
            OUT / (p + ".npz"), **{k: np.stack(a) for k, a in maps.items()}, indices=np.stack(matches)
        )
        save(
            p + ".json",
            dict(
                keys=list(maps),
                ids=[r["id"] for r in s.rows],
                refs=[r["id"] for r in s.ref],
                banks=[digest(t) for t in s.aug],
                diag=s.diag,
            ),
        )
    assert total == 774
    table("checks.csv", checks)
    save(
        "summary.json",
        dict(
            fit=fit,
            n=total,
            keys=list(maps),
            max_error=max(r["err"] for r in checks),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


if __name__ == "__main__":
    main()

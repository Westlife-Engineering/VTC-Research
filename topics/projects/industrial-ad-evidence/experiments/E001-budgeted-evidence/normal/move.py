"""NORMAL2a. Hold each query transformation fixed and change only the bank pairing."""

import numpy as np
import torch
from common import OUT, save
from contrast.score import P
from normal.geometry import Setup, encode, MOVES
from scorecard import parents, read
from smalltower.encoder import Small, digest


@torch.inference_mode()
def main():
    job = parents()[0]
    design = read(read(job)["fit"])
    model = Small(read(design["probe"])["asset"])
    total = 0
    for p in P:
        s = Setup(model, p, design["curves"])
        info = read(job, p + ".json")
        assert info["ids"] == [r["id"] for r in s.rows]
        assert [digest(x) for x in s.aug] == info["banks"]
        keys = ["query", "together", "opposite", "reference"]
        store = []
        for i, row in enumerate(s.rows):
            px, q, base, ix = s.item(i)
            maps = []
            for k, d in enumerate(MOVES):
                moved = encode(model, px, d)
                a = s.aug[1 + k]
                b = s.aug[1 + (k ^ 1)]
                assert MOVES[k ^ 1] == tuple(-x for x in d)
                matches = [(moved, s.bank), (moved, a), (moved, b), (q, a)]
                maps.append(torch.stack([1 - (x @ y.T).amax(1) for x, y in matches]))
            z = torch.stack([base[None].expand(4, -1), *maps], 1)
            assert z.shape == (4, 5, 400) and torch.isfinite(z).all()
            store.append(z.cpu().numpy())
            if i % 100 == 0:
                print(p, i, flush=True)
        np.save(OUT / (p + ".npy"), np.stack(store))
        total += len(store)
    assert total == 774
    save(
        "summary.json",
        dict(
            base=job,
            curves=design["curves"],
            products=P,
            n=total,
            keys=keys,
            moves=MOVES,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


if __name__ == "__main__":
    main()

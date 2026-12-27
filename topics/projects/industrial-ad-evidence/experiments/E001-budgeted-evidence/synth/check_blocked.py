"""D12 probe. Measure only normal-bank retrieval, not end-to-end."""

import time
import torch

from common import PRODUCTS, expired, save, product_rows, sha
from engine import Engine, tensor_hash
from kernels import packed
from roles.data import load_rgb
from synth.blocked import BlockBank
from synth.runtime import advance
from timing import observe, stat
from vision import prefix
from vision.grid import neighbors


def compare(e, side, p):
    def query(row):
        return advance(e, packed.start(e, load_rgb(row), side), 20).raster()

    ref = product_rows(p, "extra", ("extra",))["extra"]
    dev = sorted(product_rows(p, roles=("dev",))["dev"], key=lambda r: sha(("D12/" + r["id"]).encode()))[:8]
    bank = torch.stack([prefix.normalized(query(r)) for r in ref])
    items = [query(r) for r in dev]
    far = neighbors(side, e.device)
    baseline = lambda x: prefix.visual_map(x, bank, far)
    expected = [baseline(x) for x in items]
    results = dict(
        ids=[r["id"] for r in dev],
        references=[r["id"] for r in ref],
        sha=tensor_hash(bank),
        target=tensor_hash(torch.stack(expected)),
        arms={},
    )
    tiles = [0, 7, 2] if side == 392 else [0, 8, 6, 4, 3, 2]
    for tile in tiles:
        expired()
        fn = BlockBank(bank, tile) if tile else baseline
        delta = torch.stack([fn(x) - y for x, y in zip(items, expected)])
        ms = []
        for k in range(5):
            for x in items if k % 2 == 0 else reversed(items):
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                scores = fn(x)
                torch.cuda.synchronize()
                ms.append((time.perf_counter_ns() - t0) * 1e-6)
        arm = dict(
            **stat(ms),
            abs_max=float(delta.abs().max()),
            changed=int(delta.count_nonzero()),
            cells=delta.numel(),
            bank_mib=(fn.size_bytes if tile else bank.numel() * 4) / 2**20,
        )
        print(side, p, tile, arm, flush=True)
        results["arms"][tile] = arm
        del fn, scores, delta
    return results


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    e = Engine()
    out = {}
    with observe():
        for side in (392, 672):
            for p in PRODUCTS:
                out[f"{p}-{side}"] = compare(e, side, p)
    save("summary.json", out)


if __name__ == "__main__":
    main()

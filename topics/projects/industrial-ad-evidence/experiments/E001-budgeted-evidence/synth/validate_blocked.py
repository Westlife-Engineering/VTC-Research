"""D12v. Query-visible grid checks vs two separate dense implementations."""

import json

import numpy as np
import torch

from common import OUT, PRODUCTS, EXPAND, expired, save, parent_file
from engine import Engine, tensor_hash
from kernels import packed
from roles.data import load_rgb
from synth.audit import decode
from synth.blocked import BlockBank
from synth.independent import pools
from synth.runtime import advance
from vision import prefix
from vision.grid import neighbors


def compare(e, p, side, source, check):
    def query(row):
        return advance(e, packed.start(e, load_rgb(row), side), 20).raster()

    ref, seq, _ = pools(p)
    protocol = json.loads(parent_file(check, "protocol.json").read_text())
    assert [r["id"] for r in seq] == protocol["ids"]
    assert [r["id"] for r in ref] == protocol["references"]
    bank = torch.stack([prefix.normalized(query(r)) for r in ref])
    assert tensor_hash(bank) == protocol["bank_sha"]["20.raw"]
    h01 = np.load(parent_file(check, "maps.npy"), mmap_mode="r")[
        :, protocol["channels"].index("20.raw.eight")
    ]
    d9 = np.array(json.loads(parent_file(source, f"{p}-{side}.json").read_text())["b20"])
    far = neighbors(side, e.device)
    original = lambda x: prefix.visual_map(x, bank, far)
    variants = {"direct": original}
    for tile in ([2, 7] if side == 392 else [4]):
        variants[str(tile)] = BlockBank(bank, tile)
    data = []
    for i, row in enumerate(seq):
        expired()
        x = query(row)
        data.append(torch.stack([fn(x) for fn in variants.values()]).cpu())
        if i % 50 == 0:
            print(p, side, i, len(seq))
    raw = torch.stack(data)
    assert np.array_equal(raw[:, 0].topk(2).values.double().mean(-1).numpy(), d9)
    assert torch.isfinite(raw).all()
    np.save(OUT / f"{p}-{side}.npy", raw.numpy())
    save(
        f"{p}-{side}.json",
        dict(ids=protocol["ids"], channels=list(variants), ref_sha=protocol["bank_sha"]["20.raw"]),
    )
    result = {}
    for k, key in enumerate(variants):
        a = raw[:, k].numpy()
        compare = {}
        for ref_key, expected in (("d9", raw[:, 0].numpy()), ("h01", h01)):
            delta = a - expected
            compare[ref_key] = dict(
                cells=a.size, changed=int(np.count_nonzero(delta)), max_error=float(abs(delta).max())
            )
        result[key] = compare
        print(p, side, key, compare)
    return result


@torch.inference_mode()
def main():
    d9s, probe, *_ = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    sources, checks, _ = decode(json.loads(parent_file(d9s, "config.json").read_text())["parent_run_ids"])
    assert len(json.loads(parent_file(probe, "summary.json").read_text())) == 4
    torch.backends.cuda.matmul.allow_tf32 = False
    e = Engine()
    out = {}
    for p in PRODUCTS + EXPAND:
        for side in (392, 672):
            out[f"{p}-{side}"] = compare(e, p, side, sources[p], checks[p, side])
    save("summary.json", out)


if __name__ == "__main__":
    main()

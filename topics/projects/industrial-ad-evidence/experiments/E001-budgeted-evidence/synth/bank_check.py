"""Independently verify the H01 layer-20 reference tensors before combining runs."""

import json

import torch

from common import OUT, EXPAND, PRODUCTS, parent_file, save
from engine import Engine, tensor_hash
from synth.independent import pools, encode
from vision.prefix import normalized


@torch.inference_mode()
def main():
    parents = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    engine = Engine()
    hashes = {}
    for run in parents:
        old = json.loads(parent_file(run, "protocol.json").read_text())
        p, side = old["product"], old["side"]
        ref, seq, _ = pools(p)
        assert old["references"] == [r["id"] for r in ref]
        assert old["ids"] == [r["id"] for r in seq]
        bank = torch.stack([normalized(encode(engine, r, side)[2]) for r in ref])
        sha = tensor_hash(bank)
        assert sha == old["bank_sha"]["20.raw"]
        hashes[f"{p}-{side}"] = sha
        print(p, side, sha)
    assert len(hashes) == 2 * len(PRODUCTS + EXPAND)
    save("summary.json", hashes)


if __name__ == "__main__":
    main()

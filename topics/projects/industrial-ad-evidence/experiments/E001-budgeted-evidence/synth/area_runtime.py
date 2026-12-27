"""D14. End-to-end replay of D13 without heads or merger, 392 and/or 672."""

import argparse
import json

import numpy as np
import torch

from common import OUT, PRODUCTS, EXPAND, parent_file, save, sha
from engine import Engine, tensor_hash
from kernels import packed
from roles.data import load_rgb
from synth.audit import decode
from synth.blocked import BlockBank
from synth.independent import pools
from synth.runtime import advance, measure, profile
from vision import prefix
from vision.analyze import reduce
from vision.grid import neighbors

ARMS = ("stop", "dense.alone", "b20.6.alone", "b20.6.high", "b20.6.always")


class AreaRuntime:
    def __init__(self, e, run, products):
        self.engine = e
        self.banks, self.blocked, self.norm = {}, {}, {}
        self.rows, self.truth = [], {}
        self.far = {s: neighbors(s, e.device) for s in (392, 672)}
        d9s = json.loads(parent_file(run, "config.json").read_text())["parent_run_ids"][0]
        maps, checks, _ = decode(json.loads(parent_file(d9s, "config.json").read_text())["parent_run_ids"])
        for p in products:
            ref, seq, _ = pools(p)
            oracle = json.loads(parent_file(run, p + ".json").read_text())
            ids = [r["id"] for r in seq]
            assert oracle["ids"] == ids
            for side in (392, 672):
                h01 = checks[p, side]
                spec = json.loads(parent_file(h01, "protocol.json").read_text())
                assert spec["ids"] == ids and spec["references"] == [r["id"] for r in ref]
                x = torch.stack([prefix.normalized(self.encode(load_rgb(r), side)) for r in ref])
                assert tensor_hash(x) == spec["bank_sha"]["20.raw"]
                self.banks[p, side] = x
                if side == 392:
                    normal = np.array(
                        json.loads(parent_file(maps[p], p + "-392.json").read_text())["b20"][:16]
                    )
                else:
                    self.blocked[p] = BlockBank(x, 4)
                    column = spec["channels"].index("20.raw.eight")
                    heat = np.load(parent_file(h01, "maps.npy"), mmap_mode="r")[:16, column]
                    normal = reduce(heat, 6)
                self.norm[p, side] = normal.mean(), normal.std()
            for i, row in enumerate(seq):
                if row["role"] == "dev":
                    self.rows.append(row)
                    truth = {arm: oracle["scores"][arm][i] for arm in ARMS if arm != "dense.alone"}
                    truth["dense.alone"] = truth["b20.6.alone"]
                    self.truth[row["id"]] = truth
        self.rows.sort(key=lambda r: sha(("D11/32749/" + r["id"]).encode()))
        save(
            "readout.json",
            dict(
                peaks={"392": 2, "672": 6},
                retrieval={"392": "per reference", "672": "tile4 except dense.alone"},
                memory_mib={k: self.blocked[k].size_bytes / 2**20 for k in products},
                cut=1,
            ),
        )

    def encode(self, image, side):
        return advance(self.engine, packed.start(self.engine, image, side), 20).raster()

    def score(self, p, image, side, dense=False):
        x = self.encode(image, side)
        if side == 392 or dense:
            heat = prefix.visual_map(x, self.banks[p, side], self.far[side])
        else:
            heat = self.blocked[p](x)
        mean, sd = self.norm[p, side]
        raw = float(heat.topk(2 if side == 392 else 6).values.double().mean())
        return float((raw - mean) / sd)

    def __call__(self, p, image, arm):
        if arm.endswith(".alone"):
            return self.score(p, image, 672, dense=arm == "dense.alone"), False
        first = self.score(p, image, 392)
        if arm == "stop" or (arm.endswith(".high") and first <= 1):
            return first, False
        return (first + self.score(p, image, 672)) / 2, True


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("probe", "profile", "measure"))
    mode = parser.parse_args().mode
    run = json.loads((OUT / "config.json").read_text())["parent_run_ids"][0]
    torch.backends.cuda.matmul.allow_tf32 = False
    products = PRODUCTS + EXPAND
    runner = AreaRuntime(Engine(), run, products)
    if mode == "profile":
        profile(runner, arms=ARMS)
    else:
        rows = runner.rows
        if mode == "probe":
            rows = [r for p in products for r in [q for q in rows if q["product"] == p][:4]]
        measure(runner, rows, mode == "probe", arms=ARMS)


if __name__ == "__main__":
    main()

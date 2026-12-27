"""D19. Independent direct timing for a fixed-width fit-boundary gate."""

import argparse
import json
import numpy as np
import torch

from common import OUT, PRODUCTS, EXPAND, parent_file, save
from engine import Engine
from synth.area_runtime import AreaRuntime
from synth.runtime import measure, profile

ARMS = ("stop", "b20.6.alone", "b20.6.near", "b20.6.high")


class Boundary(AreaRuntime):
    def __init__(self, e, run, products):
        super().__init__(e, run, products)
        self.fit_max = {}
        self.thresholds = {}
        for p in products:
            prior = json.loads(parent_file(run, p + ".json").read_text())
            x = np.array(prior["scores"]["stop"])
            first_max = float(x[:16].max())
            self.fit_max[p] = first_max
            y = np.array(prior["scores"]["b20.6.always"])
            active = abs(x - first_max) <= 1
            z = np.where(active, y, x)
            self.thresholds[p] = float(z[:16].max())
            for rid, val in zip(prior["ids"], z):
                if rid in self.truth:
                    self.truth[rid]["b20.6.near"] = float(val)
        save("boundary.json", dict(fit_max=self.fit_max, score_cut=self.thresholds, width=1))

    def __call__(self, p, image, arm):
        if arm != "b20.6.near":
            return super().__call__(p, image, arm)
        first = self.score(p, image, 392)
        if abs(first - self.fit_max[p]) > 1:
            return first, False
        return (first + self.score(p, image, 672)) / 2, True


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("profile", "probe", "measure"))
    mode = parser.parse_args().mode
    parent = json.loads((OUT / "config.json").read_text())["parent_run_ids"][0]
    torch.backends.cuda.matmul.allow_tf32 = False
    products = PRODUCTS + EXPAND
    runner = Boundary(Engine(), parent, products)
    if mode == "profile":
        profile(runner, arms=ARMS)
    else:
        rows = runner.rows
        if mode == "probe":
            rows = [r for p in products for r in [q for q in rows if q["product"] == p][:4]]
        measure(runner, rows, mode == "probe", arms=ARMS)


if __name__ == "__main__":
    main()

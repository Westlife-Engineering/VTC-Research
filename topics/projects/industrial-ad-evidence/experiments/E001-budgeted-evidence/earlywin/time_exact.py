"""K07. Fully dynamic equality gate timing. Includes GPU to host length sync."""

import argparse
import csv
import torch
from common import OUT, parent_file, save
from accelerated.front import Layout
from contrast.standalone import VisualOnly
from earlywin.bench import measure
from earlywin.exact import Replay
from earlywin.core import population, PRODUCTS6
from roles.data import load_rgb
from scorecard import read, parents
from timing import observe, stat


class Serve(Replay):
    def run(self, im, arm):
        state, n = super().run(im, arm.split(".")[0])
        heat = self.model.banks[23](self.layout.advance(state, 23).raster())
        return float(heat.topk(2).values.double().mean())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    k6, weight, k3 = parents()[:3]
    index = {r["id"]: r for r in csv.DictReader(parent_file(k6, "samples.csv").open())}
    arms = ("full.23", "exact.23")
    products = ("audiojack",) if args.probe else PRODUCTS6
    save(
        "protocol.json",
        dict(
            arms=arms,
            products=products,
            warm=10,
            passes=2,
            includes="B1 RGB in memory to host float, all arm caches resident, bank setup and disk offline",
        ),
    )
    e = VisualOnly(weight, "7B")
    layout = Layout(e, 392)
    records = {a: [] for a in arms}
    with observe(), (OUT / "latency.jsonl").open("x") as stream:
        for p in products:
            refs, rows = population(p)
            gt = read(k3, p + "-predictions.json")
            assert gt["refs"] == [r["id"] for r in refs]
            gt["scores"]["exact.23"] = [float(index[r["id"]]["score23"]) for r in rows]
            service = Serve(layout, list(map(load_rgb, refs)), depths=(23,))
            measure(
                service,
                gt,
                rows[16:26] if args.probe else rows[16:],
                arms,
                ("warm", "forward", "reverse"),
                stream,
                records,
            )
            del service
    save("summary.json", dict(stats={a: stat(z) for a, z in records.items()}))


if __name__ == "__main__":
    main()

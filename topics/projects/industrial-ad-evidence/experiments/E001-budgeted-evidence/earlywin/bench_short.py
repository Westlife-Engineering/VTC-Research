"""K14. All paths consume the same RGB, same board and current product banks."""

import argparse
import torch
from accelerated.front import Layout
from common import OUT, save
from contrast.standalone import VisualOnly
from earlywin.bench import measure
from earlywin.bridge import Bridge
from earlywin.cached import Cached
from earlywin.compact import Compact
from earlywin.core import Early, population, PRODUCTS6
from earlywin.small import Uniform
from roles.data import load_rgb
from scorecard import read, parents
from timing import observe, stat


class Short:
    def __init__(self, layout, images):
        self.layout = layout
        self.full = Early(layout, images, (16, 23))
        self.uniform = Uniform(layout, images, (23,))
        self.compact = Compact(layout, images, (23,))
        self.bridge = Bridge(layout, images, (23,))
        self.cache = Cached(layout, images, (23,))

    def run(self, im, arm):
        name, d = arm.split(".")
        if name == "full":
            z = self.layout.advance(self.layout.begin(im), int(d)).raster()
            heat = self.full.banks[int(d)](z)
        else:
            assert d == "23"
            if name == "uniform":
                heat = self.uniform(im)[0]
            elif name == "small" or name == "compact_mean":
                heat = self.compact.run(im, "small" if name == "small" else "mean")[0][0]
            elif "cache" in name:
                heat = self.cache.run(im, name)[0][0]
            else:
                heat = self.bridge.run(im, name)[0][0]
        return float(heat.topk(2).values.double().mean())


def profile(service, im, arms):
    from torch.profiler import profile, ProfilerActivity

    output = []
    for arm in arms:
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as p:
            service.run(im, arm)
        attention = [e for e in p.events() if e.name == "aten::scaled_dot_product_attention"]
        dims = [(e.input_shapes[0][-2], e.input_shapes[1][-2]) for e in attention]
        tag, d = arm.split(".")
        assert len(dims) == int(d)
        if tag == "uniform":
            assert all(e.input_shapes[0][0] * e.input_shapes[0][-2] == 576 for e in attention)
        elif tag == "full":
            assert dims == [(784, 784)] * int(d)
        elif tag == "small":
            assert dims == [(400, 400)] * int(d)
        else:
            expect = [(384, 384)] * int(d)
            for j in (8, 16):
                if tag.endswith(("_both", "_" + str(j))):
                    expect[j - 1] = (384 if "cache" in tag else 784, 784)
            assert dims == expect, (tag, dims)
        output.append(dict(arm=arm, qk=dims, batch=[e.input_shapes[0][0] for e in attention]))
    return output


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    k13, k16, source = parents()[:3]
    best = read(k13)["best"]
    arms = tuple(
        dict.fromkeys(
            (
                "full.16",
                "full.23",
                "uniform.23",
                "small.23",
                "compact_mean.23",
                "mean_pool_both.23",
                "mean_cache_both.23",
                "fixed_cache_both.23",
                best + ".23",
            )
        )
    )
    products = PRODUCTS6[:1] if args.pilot else PRODUCTS6
    save(
        "protocol.json",
        dict(
            arms=arms,
            products=products,
            warm=10,
            passes=2,
            includes="B1 RGB in memory to host float; banks resident, disk and bank setup offline",
        ),
    )
    records = {a: [] for a in arms}
    layout = Layout(VisualOnly(source, "7B"), 392)
    with observe(), (OUT / "latency.jsonl").open("x") as stream:
        for p in products:
            refs, rows = population(p)
            gt = read(k13, p + "-predictions.json")
            canon = read(k16, p + "-predictions.json")
            assert gt["refs"] == canon["refs"] == [r["id"] for r in refs]
            assert gt["ids"] == canon["ids"] == [r["id"] for r in rows]
            gt["scores"]["mean_cache_both.23"] = canon["scores"]["mean_cache_both.23"]
            gt["scores"]["fixed_cache_both.23"] = canon["scores"]["fixed_cache_both.23"]
            service = Short(layout, list(map(load_rgb, refs)))
            if args.pilot:
                save("profile.json", dict(checks=profile(service, load_rgb(rows[16]), arms)))
            measure(
                service,
                gt,
                rows[16:26] if args.pilot else rows[16:],
                arms,
                ("warm", "forward", "reverse"),
                stream,
                records,
            )
            del service
    save("summary.json", dict(stats={a: stat(z) for a, z in records.items()}))


if __name__ == "__main__":
    main()

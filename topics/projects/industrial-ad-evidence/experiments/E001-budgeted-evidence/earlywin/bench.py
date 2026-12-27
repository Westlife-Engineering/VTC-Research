"""K04. Online from a single in-memory RGB to a synchronized FP64 host score."""

import argparse
import json
from time import perf_counter_ns
import torch
import numpy as np
from accelerated.front import Layout
from common import OUT, expired, save, sha
from contrast.standalone import VisualOnly
from earlywin.core import Early, population, PRODUCTS6
from earlywin.small import Uniform
from roles.data import load_rgb
from scorecard import parents, read
from timing import observe, stat

ARMS = ("full.16", "full.23", "uniform.23", "raw.23", "fit.23", "inner.23", "mean.23")


class Serve:
    def __init__(self, layout, images, normal):
        self.layout = layout
        self.model = Early(layout, images, (16, 23))
        self.model.fit(normal)
        self.uniform = Uniform(layout, images, (23,))

    def run(self, im, arm):
        method, k = arm.split(".")
        if method == "uniform":
            assert k == "23"
            heat = self.uniform(im)[0]
        else:
            state = self.layout.begin(im)
            if method != "full":
                model = self.model
                donor, peak, mean = model.propose(state)
                values = (
                    (peak - model.mu) / model.sd if method == "fit" else (mean if method == "mean" else peak)
                )
                plan = "inner" if method == "inner" else "half"
                index = model.win.pick(values, plan)
                state = model.resume(state, index, donor, plan)
            hidden = self.layout.advance(state, int(k)).raster()
            heat = self.model.banks[int(k)](hidden)
        return float(heat.topk(2).values.double().mean())


def compare(score, expected):
    err = abs(score - expected)
    assert err < 1.0e-11, (score, expected)
    return err


def profile(service, image, arms):
    from torch.profiler import profile, ProfilerActivity

    results = []
    for tag in arms:
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as p:
            service.run(image, tag)
        att = [evt for evt in p.events() if evt.name == "aten::scaled_dot_product_attention"]
        lengths = [evt.input_shapes[0][-2] for evt in att]
        method, d = tag.split(".")
        if method != "uniform":
            first = 784 if method == "full" else 384
            assert lengths == [first] * 7 + [784] * (int(d) - 7), lengths
        assert len(att) == int(d)
        results.append(dict(arm=tag, lengths=lengths, shapes=[e.input_shapes[0] for e in att]))
    return results


def measure(service, gt, rows, arms, stages, stream, records):
    ordered = sorted(enumerate(rows), key=lambda pair: sha(("K04/42/" + pair[1]["id"]).encode()))
    images = [(idx + 16, row, load_rgb(row)) for idx, row in ordered]
    for name in stages:
        for arm in arms[::-1] if name == "reverse" else arms:
            expired()
            order = images if name == "forward" else (images[::-1] if name == "reverse" else images[:10])
            assert len(order) >= 10
            torch.cuda.reset_peak_memory_stats()
            for i, row, image in order:
                torch.cuda.synchronize()
                t = perf_counter_ns()
                score = service.run(image, arm)
                torch.cuda.synchronize()
                ms = (perf_counter_ns() - t) * 1e-6
                err = compare(score, gt["scores"][arm][i])
                assert row["id"] == gt["ids"][i]
                item = dict(
                    arm=arm,
                    stage=name,
                    id=row["id"],
                    product=row["product"],
                    score=score,
                    ms=ms,
                    err=err,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                )
                print(json.dumps(item, allow_nan=False), file=stream)
                if name != "warm":
                    records[arm].append(ms)
            stream.flush()
        print(rows[0]["product"], name, len(order), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("probe", "measure"))
    args = parser.parse_args()
    root, source = parents()[:2]
    samples = {a: [] for a in ARMS}
    products = PRODUCTS6 if args.mode == "measure" else PRODUCTS6[:1]
    stages = ("warm", "forward", "reverse") if args.mode == "measure" else ("warm", "forward")
    save(
        "protocol.json",
        dict(
            arms=ARMS,
            products=products,
            stages=stages,
            warm=10,
            precision="fp16 tower fp32 retrieval fp64 mean",
            includes="B1 RGB in memory to host float, all arm caches resident, bank setup and disk offline",
        ),
    )
    e = VisualOnly(source, "7B")
    layout = Layout(e, 392)
    setup = {}
    with observe(), (OUT / "latency.jsonl").open("x") as stream:
        for p in products:
            refs, rows = population(p)
            gt = read(root, p + "-predictions.json")
            assert gt["refs"] == [r["id"] for r in refs]
            t = perf_counter_ns()
            service = Serve(layout, list(map(load_rgb, refs)), list(map(load_rgb, rows[:16])))
            setup[p] = dict(ms=(perf_counter_ns() - t) * 1e-6, bytes=service.model.cost)
            if args.mode == "probe":
                save("profile.json", dict(checks=profile(service, load_rgb(rows[16]), ARMS)))
            measure(
                service,
                gt,
                rows[16:] if args.mode == "measure" else rows[16:26],
                ARMS,
                stages,
                stream,
                samples,
            )
            del service
    save("summary.json", dict(setup=setup, stats={a: stat(x) for a, x in samples.items()}))


if __name__ == "__main__":
    main()

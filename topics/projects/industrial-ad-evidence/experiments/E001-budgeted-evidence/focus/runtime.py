"""R05. RGB-to-host timings for full and single-crop boundary policies on one card."""

import argparse
import json
import time

import numpy as np
import torch

from common import EXPAND, PRODUCTS, OUT, expired, parent_file, save, sha
from engine import Engine, tensor_hash
from evidence.verify import groups
from focus.context import coarse, local
from focus.patches import build, crop, encode, project, resample
from roles.data import load_rgb
from synth.blocked import BlockBank
from timing import observe, stat
from vision import prefix
from vision.grid import neighbors

ARMS = ("stop", "fixed", "wide", "native", "context", "normal")


class Request:
    def __init__(self, e, p, score):
        self.e = e
        self.p = p
        rows, h, g, refs = groups(p)
        self.rows = sorted(rows[16:], key=lambda r: sha(("R05/32749/" + r["id"]).encode()))
        self.truth = {}
        self.cut = {}
        self.norm = {}
        pred = json.loads(parent_file(score, p + "-predictions.json").read_text())
        assert [r["id"] for r in rows + h] == pred["ids"]
        for key in ARMS:
            name = key if key != "fixed" else "wide.alone"
            v = np.array(pred["scores"][name])
            self.cut[key] = v[:16].max()
            for i, q in enumerate(rows[16:], 16):
                self.truth[q["id"], key] = v[i], (
                    key in ("wide", "native", "context", "normal") and pred["gate"][i]
                )
        source = json.loads(parent_file(score, "summary.json").read_text())["index"][p]
        raw = json.loads(parent_file(source, "spec.json").read_text())["source"]
        x = np.load(parent_file(raw, p + "-392.npy"), mmap_mode="r")[:16, 0]
        first = np.sort(x, axis=-1)[:, -2:].astype(float).mean(1)
        self.norm["stop"] = first.mean(), first.std()
        for arm in ("wide", "native", "context", "normal"):
            values = np.array(pred["read"][arm][:16])
            self.norm[arm] = values.mean(), values.std()
        anchors, hi, db = [], [], []
        for row in refs:
            im = load_rgb(row)
            ctx, y = coarse(e, im)
            anchors.append(prefix.normalized(y))
            scaled = resample(im, False)
            hi.append(prefix.normalized(encode(e, scaled)))
            db.append((scaled, ctx))
        self.ref = torch.stack(anchors)
        self.bank = BlockBank(hi, 4)
        self.far = {s: neighbors(s, e.device) for s in (392, 336)}
        self.pool = {}
        self.normal = db[0][1]
        hashes = json.loads(parent_file(source, "bank.json").read_text())
        for y in range(0, 16, 4):
            for x in range(0, 16, 4):
                loc = (y, x)
                a = build(e, [im for im, _ in db], loc, 12)
                b = torch.stack([prefix.normalized(local(e, im, ctx, loc, 12)) for im, ctx in db])
                c = torch.stack([prefix.normalized(local(e, im, self.normal, loc, 12)) for im, _ in db])
                if str(loc) in hashes:
                    assert tensor_hash(c) == hashes[str(loc)][2]
                    assert tensor_hash(b) == hashes[str(loc)][0]
                self.pool["native", loc] = a
                self.pool["context", loc] = b
                self.pool["normal", loc] = c

    def high(self, image):
        heat = self.bank(encode(self.e, resample(image, False)))
        return self.standard(heat, "wide")

    def standard(self, heat, key):
        mu, sd = self.norm[key]
        raw = float(heat.topk(2 if key == "stop" else 6).values.double().mean())
        return float((raw - mu) / sd)

    def __call__(self, image, arm):
        if arm == "fixed":
            return self.high(image), False
        if arm == "context":
            ctx, z = coarse(self.e, image)
        else:
            from kernels import packed

            st = packed.start(self.e, image, 392)
            z = packed.advance(self.e, st, 20, tile=0).raster()
        orig = prefix.visual_map(z, self.ref, self.far[392])
        first = self.standard(orig, "stop")
        if arm == "stop" or abs(first - self.cut["stop"]) > 1:
            return first, False
        if arm == "wide":
            return (first + self.high(image)) / 2, True
        location, _ = project(orig.cpu().numpy(), 12)
        loc = tuple(map(int, location))
        scaled = resample(image, False)
        if arm == "native":
            z = encode(self.e, crop(scaled, loc, 12))
        else:
            z = local(self.e, scaled, self.normal if arm == "normal" else ctx, loc, 12)
        resp = prefix.visual_map(z, self.pool[arm, loc], self.far[336])
        return (first + self.standard(resp, arm)) / 2, True


def measure(runner, rows, arms, warm, stages, log, pairs):
    images = [load_rgb(r) for r in rows]
    for stage in stages:
        for arm in arms[::-1] if stage == "reverse" else arms:
            expired()
            order = list(range(len(rows)))
            if stage == "reverse":
                order.reverse()
            if stage == "warm":
                order = order[:warm]
            torch.cuda.reset_peak_memory_stats()
            for i in order:
                row, im = rows[i], images[i]
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                value, called = runner(im, arm)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns() - start) * 1e-6
                expected, on = runner.truth[row["id"], arm]
                cut = runner.cut[arm]
                error = float(abs(value - expected))
                assert error < 1e-11 and called == on and (value > cut) == (expected > cut), (
                    row["id"],
                    arm,
                    value,
                    expected,
                )
                obs = dict(
                    id=row["id"],
                    product=row["product"],
                    arm=arm,
                    stage=stage,
                    ms=elapsed,
                    second=called,
                    k=0,
                    grid=(
                        [576] if arm == "fixed" else [196, 576 if arm == "wide" else 144] if called else [196]
                    ),
                    score=value,
                    error=error,
                    alert=bool(value > cut),
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                )
                print(json.dumps(obs), file=log)
                if stage != "warm":
                    pairs[arm].append(obs)
            log.flush()
            print(runner.p, arm, stage, len(order), flush=True)


@torch.inference_mode()
def main(arms=ARMS, implementation=Request):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("probe", "measure", "profile"))
    parser.add_argument("--products", nargs="+", choices=PRODUCTS + EXPAND, default=PRODUCTS + EXPAND)
    args = parser.parse_args()
    source = json.loads((OUT / "config.json").read_text())["parent_run_ids"][0]
    e = Engine()
    pairs = {k: [] for k in arms}
    setup = {}
    warm = 2 if args.mode == "probe" else 10
    stages = ("warm", "forward") if args.mode == "probe" else ("warm", "forward", "reverse")
    save(
        "protocol.json",
        dict(
            arms=arms,
            products=args.products,
            batch=1,
            k=0,
            depth=20,
            warm_per_product=warm,
            stages=stages,
            source="memory RGB",
            end="host synchronized score",
            mode=args.mode,
        ),
    )
    with observe(), (OUT / "latency.jsonl").open("x") as log:
        for p in args.products:
            start = time.perf_counter()
            runner = implementation(e, p, source)
            setup[p] = time.perf_counter() - start
            if args.mode == "profile":
                from torch.profiler import profile, ProfilerActivity

                row = next(r for r in runner.rows if runner.truth[r["id"], "wide"][1])
                image = load_rgb(row)
                ops = {}
                for key in arms:
                    with profile(activities=[ProfilerActivity.CPU]) as prof:
                        score, active = runner(image, key)
                    expected, gate = runner.truth[row["id"], key]
                    assert abs(score - expected) < 1e-11 and active == gate
                    ops[key] = {
                        ev.key: ev.count for ev in prof.key_averages() if "scaled_dot_product" in ev.key
                    }
                    assert ops[key]
                save("summary.json", dict(ops=ops, product=p))
                return
            rows = runner.rows[:8] if args.mode == "probe" else runner.rows
            measure(runner, rows, arms, warm, stages, log, pairs)
            del runner
    results = {}
    for key, events in pairs.items():
        values = [r["ms"] for r in events]
        results[key] = dict(
            **stat(values),
            peak_mib=max(r["peak_mib"] for r in events),
            max_error=max(r["error"] for r in events),
            second=sum(r["second"] for r in events)
        )
        print(key, results[key])
    save("summary.json", dict(arms=results, setup=setup))


if __name__ == "__main__":
    main()

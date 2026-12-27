"""K30. B1 decision service. Retile references, never reselect using an unseen map."""

import argparse
import json
import time
import numpy as np
import torch
from accelerated.bench import stamp
from accelerated.retile import retile, StripedLayout
from accelerated.sequence import Policy
from accelerated.stripes import Stripes
from accelerated.wide import normal
from common import OUT, expired, save, sha
from contrast.standalone import VisualOnly
from earlywin.taper import Taper, load
from earlywin.width import load as load_base, DEPTHS
from earlywin.taper_score import RULES, SPEC, plan
from roles.data import load_rgb
from scorecard import read, parents
from timing import observe, stat
from vision.analyze import reduce


def policy(name, mode):
    pair, guards = RULES[name]
    levels = tuple(d for d, _ in guards) + (pair[1],) if guards else tuple(dict.fromkeys(pair))
    assert mode in ("all", "need") and (guards or mode == "all")
    return Policy(name, levels, guards, mode)


class Detector:
    def __init__(self, runtime, arm, rule, mode, table):
        self.runtime = runtime
        self.arm = arm
        self.strategy = policy(rule, mode)
        self.stats = normal(table, {rule: self.strategy})
        self.bound = self.stats["cut"][rule]

    def score(self, im):
        s = self.runtime
        before, choice, n = SPEC[self.arm]
        a = self.strategy
        need = a.kind == "need"
        state = s.start(im, "full" if before else self.arm)
        # Mean ranking needs input embeddings. Retain a reference until the width decision.
        embedding = state.x if before and choice == "mean" else None
        reduced = not before
        heat = None
        values = []
        reads = 0
        for i, d in enumerate(a.levels):
            if not reduced and d > before:
                s.advance(state, before)
                if choice in ("peak", "single"):
                    if heat is None:
                        heat = s.read_map(state)
                        reads += 1
                    priority = s.peaks(heat, 1 if choice == "single" else 2)
                elif choice == "mean":
                    priority = s.embedding(s.layout.resume(embedding, 0))
                else:
                    assert choice == "fixed"
                    priority = None
                state = s.narrow(state, n, priority)
                reduced = True
            s.advance(state, d)
            m = s.read_map(state)
            reads += 1
            if before == d:
                heat = m
            top = m.topk(2).values.double().mean()
            if need:
                value = (float(top) - self.stats["mu"][d]) / self.stats["sd"][d]
                values.append(value)
                if i < len(a.guards):
                    r = a.guards[i][1]
                    if value + r <= self.bound or value - r > self.bound:
                        break
            else:
                values.append(top)
        if not need:
            raw = torch.stack(values).tolist() if len(values) > 1 else [float(values[0])]
            values = [
                (v - self.stats["mu"][j]) / self.stats["sd"][j] for j, v in zip(a.levels, raw, strict=True)
            ]
        alert = a.score(values, self.bound)
        return bool(alert), a.levels[len(values) - 1], reads, tuple(values)


def audit_setup(runtime, data, arms, ref, engine, label):
    settings = {}
    for key in arms:
        arm, rule, mode = key.split(".")
        raw = {d: reduce(data[arm, d], 2) for d in DEPTHS}
        fit = np.stack([raw[d][:16] for d in DEPTHS], 1)
        service = Detector(runtime, arm, rule, mode, fit)
        expected, alert, depth, reads, _ = plan(raw, arm, rule)
        assert service.bound == expected[:16].max()
        levels = service.strategy.levels
        if mode == "all":
            depth = np.full_like(depth, levels[-1])
            b, c, n = SPEC[arm]
            n_extra = int(b > 0 and b < levels[-1] and b not in levels and c in ("peak", "single"))
            reads = np.full_like(reads, len(levels) + n_extra)
        ref[key] = alert, depth, reads, raw
        engine[key] = service
        settings[key] = service.stats
    save(label + "-stats.json", settings)


def check(tag, i, result, expected, service):
    pred, depth, reads, values = result
    a, d, r, v = expected
    assert pred == a[i] and depth == d[i] and reads == r[i], (tag, i, pred, a[i], depth, d[i], reads, r[i])
    for level, score in zip(service.strategy.levels, values):
        y = (v[level][i] - service.stats["mu"][level]) / service.stats["sd"][level]
        assert score == y, (tag, level, i, score, y)


def evaluate(runtime, rows, data, arms, stream, samples, pilot):
    ref = {}
    engine = {}
    product = rows[0]["product"]
    audit_setup(runtime, data, arms, ref, engine, product)
    order = sorted(range(16, len(rows)), key=lambda j: sha(("K30/42/" + rows[j]["id"]).encode()))
    if pilot:
        order = order[:10]
    images = {i: load_rgb(rows[i]) for i in order}
    rng = np.random.default_rng([9332, len(rows)])
    seq = rng.permutation(len(arms)).tolist()
    for phase in ("warm", "forward", "reverse"):
        schedule = seq[::-1] if phase == "reverse" else seq
        index = order[:10] if phase == "warm" else (order if phase == "forward" else order[::-1])
        for k in schedule:
            key = arms[k]
            detector = engine[key]
            expired()
            for i in index:
                image = images[i]
                torch.cuda.reset_peak_memory_stats()
                t = stamp()
                c = time.process_time_ns()
                result = detector.score(image)
                ms = (stamp() - t) * 1.0e-6
                cpu = (time.process_time_ns() - c) * 1.0e-6
                check(key, i, result, ref[key], detector)
                alert, depth, reads, val = result
                rec = dict(
                    product=product,
                    arm=key,
                    id=rows[i]["id"],
                    stage=phase,
                    ms=ms,
                    cpu_ms=cpu,
                    alert=alert,
                    depth=depth,
                    reads=reads,
                    z=val,
                    err=0,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                )
                print(json.dumps(rec, allow_nan=False), file=stream)
                if phase != "warm":
                    samples[key].append(ms)
            stream.flush()
        print(product, phase, len(index), flush=True)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    k29, source = parents()[:2]
    index = read(k29)["index"]
    old = read(read(k29)["source"])["index"]
    products = tuple(index)[:1] if args.pilot else tuple(index)
    assert len(set(args.arms)) == len(args.arms)
    save(
        "protocol.json",
        dict(
            arms=args.arms,
            products=products,
            source=k29,
            workers=4,
            tiles=[2, 7],
            warm=10,
            boundary="B1 resident PIL RGB to host decision",
            fit="offline K28/K21 trainfit maps",
            prefix="request reuses detector map if selected depth has already been read",
        ),
    )
    samples = {a: [] for a in args.arms}
    with observe(), (OUT / "latency.jsonl").open("x") as stream:
        pool = Stripes(4)
        try:
            layout = StripedLayout(VisualOnly(source, "7B"), pool)
            for p in products:
                _, rows, h, g, ref, data = load(index[p])
                data.update(load_base(old[p])[-1])
                runtime = Taper(layout, list(map(load_rgb, ref)))
                for depth in DEPTHS:
                    runtime.model.banks[depth] = retile(runtime.model.banks[depth])
                evaluate(runtime, rows, data, args.arms, stream, samples, args.pilot)
                del runtime
        finally:
            pool.close()
    save("summary.json", dict(stats={a: stat(t) for a, t in samples.items()}))


if __name__ == "__main__":
    main()

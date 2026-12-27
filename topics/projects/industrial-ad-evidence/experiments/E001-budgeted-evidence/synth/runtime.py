"""D11t. Exact RGB-to-host frozen two-scale policies, no language model calls."""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import OUT, PRODUCTS, EXPAND, expired, parent_file, save, sha
from engine import Engine
from kernels import packed
from roles.data import load_rgb
from synth.independent import pools
from synth.train import network
from timing import observe, stat
from vision import prefix
from vision.grid import neighbors

ARMS = ("stop", "b20_672", "b20.high", "mix.high", "mix.always")


def advance(engine, state, depth):
    return packed.advance(engine, state, depth, tile=0 if state.side == 392 else None)


def lookup(engine, image, side):
    st = packed.start(engine, image, side)
    v16 = advance(engine, st, 16).raster().float().mean(1)
    v20 = advance(engine, st, 20).raster()
    out = prefix.merger(engine, advance(engine, st, 32))
    return prefix.normalized(v20), F.normalize(v16, dim=-1), F.normalize(out.float(), dim=-1)


def vision_features(states, bank):
    # The vision-only heads mask the six pixel features and their residuals.
    channels = []
    for rep, refs in zip(states, bank, strict=True):
        unit = F.normalize(rep, dim=-1)
        same = (refs * unit).sum(-1).max(0).values
        any_pos = (unit @ refs.flatten(0, 1).T).amax(1)
        channels.extend([rep.norm(dim=-1), 1 - same, 1 - any_pos])
    f = torch.stack(channels, -1)
    x = torch.cat((torch.zeros_like(f), f), 1)
    pool = F.avg_pool2d(x.T.reshape(1, 12, 24, 24), 3, 1, 1, count_include_pad=False)
    return torch.cat((x, x - pool.flatten(2)[0].T), 1).cpu()


def mlp_features(x, model):
    net, mu, sigma, mask = model
    return net(((x - mu) / sigma) * mask).squeeze(-1).topk(2).values.mean(-1).numpy()


class Runtime:
    def __init__(self, e, run, products):
        self.engine = e
        self.models = {}
        self.banks = {}
        self.far = {s: neighbors(s, e.device) for s in (392, 672)}
        self.norm = {}
        self.truth = {}
        self.rows = []
        sources = {}
        for parent in json.loads(parent_file(run, "config.json").read_text())["parent_run_ids"]:
            cfg = json.loads(parent_file(parent, "config.json").read_text())
            if cfg["tag"].startswith("D9-"):
                for p in json.loads(parent_file(parent, "summary.json").read_text()):
                    sources[p] = parent
            elif cfg["tag"].startswith(("D6a-", "D6z-")):
                m = json.loads(parent_file(parent, "settings.json").read_text())
                assert m["features"] == "vision"
                for target in ("position", "delta"):
                    state = torch.load(
                        parent_file(parent, target + "-best.pt"), weights_only=False, map_location="cpu"
                    )
                    net = network()
                    net.load_state_dict(state["net"])
                    self.models[target, m["seed"]] = (
                        net.eval(),
                        torch.tensor(m["mu"]),
                        torch.tensor(m["sigma"]),
                        torch.tensor(m["mask"]),
                    )
        assert len(self.models) == 6
        for p in products:
            ref, seq, _ = pools(p)
            oracle = json.loads(parent_file(run, p + "-all.json").read_text())
            assert oracle["ids"] == [r["id"] for r in seq]
            source = sources[p]
            selected = json.loads(parent_file(source, f"{p}-selection.json").read_text())
            assert selected["ref"] == [r["id"] for r in ref] and selected["ids"] == oracle["ids"]
            for side in (392, 672):
                base = np.array(json.loads(parent_file(source, f"{p}-{side}.json").read_text())["b20"])
                self.norm[p, side] = (base[:16].mean(), base[:16].std())
                if side == 672:
                    oracle["scores"]["b20_672"] = ((base - base[:16].mean()) / base[:16].std()).tolist()
                vectors = [lookup(e, load_rgb(r), side) for r in ref]
                self.banks[p, side] = tuple(torch.stack(v) for v in zip(*vectors))
            fit_x = torch.tensor(np.load(parent_file(source, p + "-672.npy"), mmap_mode="r")[:16].copy())
            for key, model in self.models.items():
                fit = mlp_features(fit_x, model)
                self.norm[p, key] = fit.mean(), fit.std()
            for i, r in enumerate(seq):
                if r["role"] == "dev":
                    self.rows.append(r)
                    self.truth[r["id"]] = {arm: oracle["scores"][arm][i] for arm in ARMS}
        self.rows.sort(key=lambda r: sha(("D11/32749/" + r["id"]).encode()))

    def score20(self, p, image, side):
        state = advance(self.engine, packed.start(self.engine, image, side), 20)
        z = prefix.top2(prefix.visual_map(state.raster(), self.banks[p, side][0], self.far[side]))
        mu, sd = self.norm[p, side]
        return float((z - mu) / sd)

    def mix(self, p, image):
        st = packed.start(self.engine, image, 672)
        v16 = advance(self.engine, st, 16).raster().float().mean(1)
        mer = prefix.merger(self.engine, advance(self.engine, st, 32)).float()
        features = vision_features((v16, mer), self.banks[p, 672][1:])
        targets = []
        for target in ("position", "delta"):
            scales = []
            for seed in range(32749, 32752):
                key = target, seed
                mu, sd = self.norm[p, key]
                response = mlp_features(features, self.models[key])
                scales.append((response - mu) / sd)
            targets.append(np.mean(scales))
        return float(np.mean(targets))

    def __call__(self, p, image, arm):
        if arm == "b20_672":
            return self.score20(p, image, 672), False
        first = self.score20(p, image, 392)
        active = arm == "mix.always" or (arm != "stop" and first > 1)
        if not active:
            return first, False
        second = self.score20(p, image, 672) if arm == "b20.high" else self.mix(p, image)
        return (first + second) / 2, True


def profile(runner, arms=("stop", "b20_672", "mix.always")):
    from torch.profiler import profile as trace, ProfilerActivity

    row = runner.rows[0]
    p = row["product"]
    im = load_rgb(row)
    results = {}
    for arm in arms:
        with trace(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            score, _ = runner(p, im, arm)
        expected = runner.truth[row["id"]][arm]
        ops = {event.key: event.count for event in prof.key_averages() if "scaled_dot_product" in event.key}
        assert ops and abs(score - expected) < 1e-5
        results[arm] = dict(ops=ops, abs_diff=abs(score - expected))
        del prof
    save("summary.json", results)


def check(runner, row, arm, score, active):
    expected = runner.truth[row["id"]]
    assert np.isfinite(score) and abs(score - expected[arm]) < 1e-5, (arm, score, expected[arm])
    if arm.endswith(".near"):
        assert active == (abs(expected["stop"] - runner.fit_max[row["product"]]) <= 1)
    else:
        assert active == (arm.endswith(".always") or (arm.endswith(".high") and expected["stop"] > 1))
    return abs(score - expected[arm])


def measure(runner, rows, probe, arms=ARMS):
    images = [load_rgb(row) for row in rows]
    assert len(rows) == len({r["id"] for r in rows})
    save(
        "plan.json",
        dict(
            ids=[r["id"] for r in rows],
            arms=arms,
            batch=1,
            warm=1 if probe else 10,
            backend={"392": "cached", "672": "packed"},
            k=0,
            refs=8,
            source="resident decoded RGB",
            end="synchronized host score",
        ),
    )
    seen = {}
    per = {}
    peaks = {}
    with observe(), (OUT / "latency.jsonl").open("x") as f:
        for stage in (("warmup", "forward") if probe else ("warmup", "forward", "reverse")):
            for arm in (arms[::-1] if stage == "reverse" else arms):
                expired()
                torch.cuda.reset_peak_memory_stats()
                order = list(range(len(rows)))
                if stage == "reverse":
                    order.reverse()
                if stage == "warmup":
                    order = order[: 1 if probe else 10]
                for i in order:
                    row = rows[i]
                    p = row["product"]
                    image = images[i]
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    score, active = runner(p, image, arm)
                    torch.cuda.synchronize()
                    ms = (time.perf_counter_ns() - start) * 1e-6
                    error = check(runner, row, arm, score, active)
                    assert seen.setdefault((row["id"], arm), score) == score
                    data = dict(
                        id=row["id"],
                        product=p,
                        stage=stage,
                        arm=arm,
                        ms=ms,
                        score=score,
                        error=error,
                        second=active,
                        k=0,
                        grid=(
                            [576]
                            if arm == "b20_672" or arm.endswith(".alone")
                            else [196, 576] if active else [196]
                        ),
                        layers=[20, 32 if arm.startswith("mix") else 20] if active else [20],
                    )
                    print(json.dumps(data), file=f)
                    if stage != "warmup":
                        per.setdefault(arm, []).append(data)
                peaks[arm] = max(peaks.get(arm, 0), torch.cuda.max_memory_allocated())
                f.flush()
                print(stage, arm, len(order))
    summary = {}
    for arm, records in per.items():
        assert len(records) == len(rows) * (1 if probe else 2)
        summary[arm] = dict(
            **stat([r["ms"] for r in records]),
            peak_mib=peaks[arm] / 2**20,
            second=sum(r["second"] for r in records),
            max_error=max(r["error"] for r in records),
            exact=sum(r["error"] == 0 for r in records),
        )
    print(summary)
    save("summary.json", dict(arms=summary, probe=probe, n=len(rows)))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("profile", "probe", "measure"))
    parser.add_argument("--products", nargs="+", choices=PRODUCTS + EXPAND, default=PRODUCTS + EXPAND)
    args = parser.parse_args()
    parent, *_ = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    e = Engine()
    runner = Runtime(e, parent, args.products)
    if args.mode == "profile":
        profile(runner)
    else:
        rows = runner.rows
        if args.mode == "probe":
            rows = [r for p in args.products for r in [q for q in rows if q["product"] == p][:4]]
        measure(runner, rows, args.mode == "probe")


if __name__ == "__main__":
    main()

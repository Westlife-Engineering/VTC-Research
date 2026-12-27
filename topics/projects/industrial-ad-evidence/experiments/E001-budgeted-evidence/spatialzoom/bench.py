"""DINO13b. Single-card synchronized B1, with real low-resolution heat maps."""

from dataclasses import dataclass, asdict
import json, sys
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT, expired, parent_file, save
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare, device_rgb
from fastpixels.probe import runtime
from roles.data import load_rgb
from scorecard import read, parents
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.service import upload, combine, shuffle
from smalltower.stream import cycle, request
from smalltower.views import Forward, Trial, View, views, reference, prior
from spatialzoom.short import BANKS, libraries, pack
from spatialzoom.service import Zoom
from timing import observe

HEAD = View(280)
BASE = "280b12.784b12f.r15.need"
MAIN = "280b12.mix196sample.complete.r15.need"


@dataclass(frozen=True)
class ZoomView(View):
    key: str = ""
    bank: int = 0

    @property
    def name(self):
        return self.key + "." + BANKS[self.bank]

    @property
    def source(self):
        return self.method + "." + self.name


def plan():
    arms = [Trial(HEAD), Trial(View(504)), Trial(View(588)), Trial(View(588, (11, 12)))]
    arms.extend(Trial(HEAD, v, "r15", "need") for v in [View(784, (12,), "far32"), View(588, (11, 12))])
    for k, b in (("mix196sample", 0), ("mix196sample", 1), ("mix343", 0), ("center343", 2), ("center392", 2)):
        v = ZoomView(784, (12,), "far32", k, b)
        modes = ("need", "all", "perm") if (k, b) == ("mix196sample", 0) else ("need",)
        arms.extend(Trial(HEAD, v, "r15", mode) for mode in modes)
    out = {a.name: a for a in arms}
    assert len(out) == len(arms) and MAIN in out and BASE in out
    return out


def config(quality):
    index = {int(s): r for s, r in read(quality)["index"].items() if int(s) in (280, 504, 588, 784)}
    return reference(index)


def oracle(p, ids, ref, scores, arms):
    data = {v: prior(v, ref, ids) for v in views(arms) if not isinstance(v, ZoomView)}
    for job in scores:
        assert ids == read(job, p + ".json")["ids"]
        with np.load(parent_file(job, p + ".npz")) as rec:
            for v in views(arms):
                if isinstance(v, ZoomView) and v.source + ".score" in rec:
                    assert v not in data
                    data[v] = (rec[v.source + ".score"][:, None], rec[v.source + ".coords"][:, None, :])
    assert set(data) == set(views(arms))
    return data


class Runtime(Forward):
    def __init__(self, tower, programs, refs, train, arms):
        initial = {k: a for k, a in arms.items() if not isinstance(a.y, ZoomView)}
        super().__init__(programs, [device_rgb(load_rgb(r)) for r in refs], train, initial)
        stages = [v for v in views(arms) if isinstance(v, ZoomView)]
        keys = tuple(dict.fromkeys(v.key for v in stages))
        (banks, _), self.prep = timed(lambda: libraries(tower, refs, keys))
        for v in stages:
            bank = banks[v.key][v.bank]
            self.stage[v] = programs[v.key], bank
            cfg, t = timed(lambda: self.observe(v, train))
            self.fit[v] = dict(**cfg, setup=t, build=None, full_bytes=bank.numel() * 4, tile_bytes=0)
        for k, a in arms.items():
            if k not in initial:
                x = self.fit[HEAD]["z"]
                y = self.fit[a.y]["z"]
                self.cut[k] = max(combine(i, j, a.op) for i, j in zip(x, y, strict=True))

    def head_map(self, rgb):
        prog, banks = self.stage[HEAD]
        x = upload(prog, rgb)[0]
        self.current = banks[12].whole(pack(x))

    def one(self, v, rgb):
        if v == HEAD:
            self.head_map(rgb)
            raw, _, pair = self.stage[HEAD][1][12].choose(self.current, "g2")
            n = 400
        elif isinstance(v, ZoomView):
            prog, bank = self.stage[v]
            prog.low.copy_(self.current)
            features, ids = upload(prog, rgb)
            raw, pair = prog.read(features, ids, bank, v.method)
            n = len(ids)
        else:
            return super().one(v, rgb)
        z, first, second = torch.cat([raw[None], pair.double()]).cpu().tolist()
        return [z], [[int(first), int(second)]], [n], [1]

    def observe(self, v, train):
        if not isinstance(v, ZoomView):
            return super().observe(v, train)
        raw = []
        for im in train:
            self.head_map(im)
            raw.append(self.one(v, im)[0])
        x = np.array(raw)
        mu = x.mean(0)
        sd = x.std(0)
        assert sd.min() > 1e-8
        return dict(raw=raw, mu=mu.tolist(), sd=sd.tolist(), z=((x - mu) / sd).mean(1).tolist())


def serve(p, tower, programs, arms, ref, scores, probe, log):
    rows, h, g, refs = groups(p)
    ids = [r["id"] for r in rows + h]
    truth = oracle(p, ids, ref, scores, arms)
    train = [device_rgb(load_rgb(r)) for r in rows[:16]]
    service = Runtime(tower, programs, refs, train, arms)
    del train
    with np.load(parent_file(scores[1], p + ".npz")) as src:
        count = int(src[arms[MAIN].y.source + ".call"][16 : len(rows)].sum())
    mask = shuffle(p, len(rows) - 16, count)
    dev = rows[16:26] if probe else rows[16:]
    images = [load_rgb(r) for r in dev]
    base = torch.cuda.memory_allocated() / 2**20
    save(
        p + ".json",
        dict(
            ids=[r["id"] for r in dev],
            cut=service.cut,
            mask=mask,
            train=ids[:16],
            references=[r["id"] for r in refs],
            resident_mib=base,
            zoom_build=service.prep,
            fit={v.name: c for v, c in service.fit.items()},
        ),
    )
    seen = {}
    count = 0
    for phase, order, pos in cycle(images, arms, p):
        for name in order:
            expired()
            a = arms[name]
            for i in pos:
                force = mask[i] if a.mode == "perm" else None
                (flag, obs), stats = request(lambda im: service.score(im, name, a, force), images[i])
                assert seen.setdefault((name, i), (flag, obs)) == (flag, obs)
                error = 0.0
                for v, (z, raw, where, work, calls) in zip((a.x, a.y), obs):
                    u, j = truth[v]
                    assert where == j[16 + i].tolist(), (p, name, i, where, j[16 + i])
                    error = max(error, float(abs(u[16 + i] - raw).max()))
                assert error < 2.0e-6
                event = dict(
                    phase=phase,
                    product=p,
                    id=dev[i]["id"],
                    index=i,
                    arm=name,
                    alert=flag,
                    threshold=service.cut[name],
                    called=len(obs) > 1,
                    obs=obs,
                    error=error,
                    above_mib=stats["peak_mib"] - base,
                    **stats
                )
                print(json.dumps(event, allow_nan=False), file=log)
                count += 1
            log.flush()
        print(p, phase, len(pos), count, flush=True)
    assert len(seen) == len(arms) * len(dev)
    return count


@torch.inference_mode()
def main():
    quality, check, pix = parents()[:3]
    scores = parents()[3:5]
    assert read(check)["positions"] == 0 and read(pix)["byte_count"] > 0
    ref = config(quality)
    asset = read(read(quality)["index"]["280"])["asset"]
    probe = "--probe" in sys.argv
    arms = plan()
    products = P[:1] if probe else P
    with observe(), (OUT / "latency.jsonl").open("x") as log:
        tower, model = timed(lambda: Small(asset))
        _, warm = timed(lambda: prepare((280, 504, 588, 784)))
        programs = {}
        prep = {}
        for v in views(arms):
            key = v.key if isinstance(v, ZoomView) else (v.side, v.taps)
            if key in programs:
                continue
            programs[key], prep[str(key)] = timed(
                lambda: Zoom(tower, v.key) if isinstance(v, ZoomView) else Several(tower, v.side, v.taps)
            )
        count = sum(serve(p, tower, programs, arms, ref, scores, probe, log) for p in products)
    assert count == len(arms) * (30 if probe else 2 * 506 + 6 * 10)
    save(
        "summary.json",
        dict(
            asset=asset,
            scores=scores,
            quality=quality,
            check=check,
            pixels=pix,
            arms={k: asdict(a) for k, a in arms.items()},
            model=model,
            programs=prep,
            resize=warm,
            env=runtime(),
            products=products,
            batch=1,
            warm=10,
            probe=probe,
            total=count,
            scope="Current RGB -> host binary decision with all original peak coordinates; one upload; graphs and per-product banks resident.",
        ),
    )


if __name__ == "__main__":
    main()

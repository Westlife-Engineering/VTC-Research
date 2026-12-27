"""DINO35a. Exchange RGB before preprocessing, then rerun both scales."""
from dataclasses import dataclass
import csv
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import expired, parent_file, save, sha
from dose.spot_plan import ARMS
from evidence.verify import groups, mask_pixels
from fastpixels import device_rgb, prepare
from roles.data import load_rgb
from scorecard import read, parents, table
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload, combine, need
from smalltower.stream import Program

SIDES = (280, 784)
LABELS = ("280b12", "784b12f")
CUT = 2 * np.sqrt(2048 / (2 * np.pi))


@dataclass(frozen=True)
class Pair:
    raw: tuple
    peaks: tuple


class Runtime:
    def __init__(self, asset, refs):
        prepare(SIDES)
        tower = Small(asset)
        self.models = [Program(tower, s) for s in SIDES]
        sample = [device_rgb(load_rgb(r)) for r in refs]
        self.banks = [
            PeakBank(torch.stack([upload(prog, pix).clone() for pix in sample]), prog.side, tile=0)
            for prog in self.models
        ]
        self.count = 0

    def __call__(self, rgb):
        expired()
        values = []
        for prog, bank, mode in zip(self.models, self.banks, ("g2", "far32"), strict=True):
            feat = upload(prog, rgb)
            d = bank.whole(F.normalize(feat.float().view(-1, 384), dim=-1))
            score, _, pair = bank.choose(d, mode)
            values.append(torch.cat([score[None], pair.double()]))
        a, b = torch.stack(values).tolist()
        self.count += 1
        return Pair((a[0], b[0]), tuple(map(int, a[1:] + b[1:])))


def check(p, fixed, plan, rows, h, base):
    ids = [r["id"] for r in rows + h]
    assert read(fixed, p + ".json")["ids"] == ids
    raw = np.array([base[i].raw for i in ids])
    mu = raw[:16].mean(0)
    sd = raw[:16].std(0)
    z = (raw - mu) / sd
    scores = np.array([combine(x, y, "r15") for x, y in z])
    t = scores[:16].max()
    with np.load(parent_file(fixed, p + ".npz")) as f:
        truth = np.stack([f[k + ".score"] for k in LABELS] + [f["mean.score"]], axis=1)
        err = np.max(np.abs(np.column_stack([z, scores]) - truth), axis=0)
        assert max(err) < 2.e-4, err
        np.testing.assert_array_equal(scores > t, truth[:, -1] > max(truth[:16, -1]))
    with np.load(parent_file(plan, p + ".npz")) as f:
        assert ids[16:len(rows)] == f["ids"].tolist()
        alarm = f["alerts"][:, ARMS.index("mix")]
        high = f["calls"][:, ARMS.index("mix")]
        support = f["supports"][:, ARMS.index("mix")]
        np.testing.assert_array_equal(scores[16:len(rows)] > t, alarm)
        np.testing.assert_array_equal([need(x, t, "r15") for x in z[16:len(rows), 0]], high)
    return dict(mu=mu.tolist(), sd=sd.tolist(), threshold=t, error=err.tolist()), alarm, high, support


def positions(p, prefix, dev, alarm, support):
    points = [q for q in csv.DictReader(parent_file(prefix, "points.csv").open()) if q["product"] == p]
    assert [int(r["j"]) for r in points] == np.flatnonzero(alarm).tolist()
    keys = read(prefix)["keys"]
    orders = {}
    with np.load(parent_file(prefix, p + ".npz")) as f:
        for i, q, ranking in zip(f["index"], points, f["order"], strict=True):
            assert i == int(q["j"]) and q["id"] == dev[i]["id"]
            n = int(q["grid"])
            yy, xx = np.divmod([int(q["first"]), int(q["second"])], n)
            d = float(np.hypot(np.diff(yy)[0], np.diff(xx)[0]) * 1024 / n)
            take = {k: np.sort(ranking[keys.index(k), :2048].astype(int)) for k in ("circle", "axis", "normal")}
            np.testing.assert_array_equal(take["circle"], np.sort(support[i]))
            orders[q["id"]] = (d, take)
    return orders


def original(r):
    if not r["label"]:
        return np.array([], dtype=int)
    y, x = mask_pixels(r["mask_path"], r["mask_sha256"])
    return y * 1024 + x


def masks(r, report):
    m = original(r)
    s = {}
    if len(m):
        s["mask"] = m
    if report:
        s.update(report[1])
        a = s["circle"]
        if len(m):
            s["inside"] = np.intersect1d(a, m, assume_unique=True)
            s["missed"] = np.setdiff1d(m, a, assume_unique=True)
            s["context"] = np.setdiff1d(a, m, assume_unique=True)
            assert len(s["inside"]) + len(s["missed"]) == len(m)
            assert len(s["inside"]) + len(s["context"]) == len(a)
    for k, ids in list(s.items()):
        # Flip the highest bit of both coordinates. Translation modulo 1024.
        s[k + "_shift"] = np.sort(ids ^ ((512 << 10) + 512))
    return m, s


def put(record, name, pair, cfg):
    x, y = [(a - m) / d for a, m, d in zip(pair.raw, cfg["mu"], cfg["sd"], strict=True)]
    score = combine(x, y, "r15")
    for k, value in zip(("x", "y", "score", "x1", "x2", "y1", "y2"),
                        (x, y, score, *pair.peaks), strict=True):
        record[name + "_" + k] = value


def exchange(model, pix, base, a, b, ix):
    if not len(ix):
        return base[a], 0, 0.
    rgb = pix[a].clone()
    loc = torch.as_tensor(ix, dtype=torch.long, device=rgb.device)
    src = pix[b].view(-1, 3)[loc]
    dst = rgb.view(-1, 3)[loc]
    delta = src.int() - dst.int()
    changed = (delta != 0).any(1).sum()
    power = delta.square().long().sum()
    rgb.view(-1, 3)[loc] = src
    return model(rgb), int(changed), int(power)


def run(p):
    asset, fixed, plan, prefix = parents()[:4]
    assert read(plan)["fixed"] == fixed and read(prefix)["plan"] == plan
    rows, h, group, refs = groups(p)
    dev = rows[16:]
    model = Runtime(asset, refs)
    inputs = {r["id"]: device_rgb(load_rgb(r)) for r in rows + h}
    base = {k: model(im) for k, im in inputs.items()}
    cfg, alarm, high, support = check(p, fixed, plan, rows, h, base)
    orders = positions(p, prefix, dev, alarm, support)
    print(p, cfg, int(alarm.sum()), flush=True)
    paired = {r["matched_id"]: r for r in h}
    normal = [r["id"] for r in dev if not r["label"]]
    log = []
    info = []
    for i, r in enumerate(dev):
        a = r["id"]
        if not r["label"] and not alarm[i]:
            continue
        candidates = sorted((k for k in normal if k != a), key=lambda k: sha(("D35/" + a + k).encode()))
        b, c = candidates[:2]
        options = [("dev", b, -1)]
        if a in paired:
            options.append(("G02", paired[a]["id"], paired[a]["time_gap"]))
        rep = orders.get(a)
        m, selections = masks(r, rep)
        common = dict(product=p, id=a, positive=bool(r["label"]), tiny=bool(r["tiny"]),
                      alarm=bool(alarm[i]), high=bool(high[i]), cut=cfg["threshold"], size=len(m),
                      distance=rep[0] if rep else -1, far=bool(rep and rep[0] > CUT),
                      inside=len(selections.get("inside", [])))
        info.append(common)
        for donor, b, gap in options:
            seen = {}
            for scope, ix in selections.items():
                sig = sha(ix.astype("<i4").tobytes())
                record = dict(**common, donor=donor, b=b, c=c, gap=gap, scope=scope,
                              area=len(ix), hit=len(np.intersect1d(ix, m, assume_unique=True)), sig=sig)
                for key, src in zip("abc", (a, b, c), strict=True):
                    put(record, key, base[src], cfg)
                if sig not in seen:
                    seen[sig] = {
                        k: exchange(model, inputs, base, v, w, ix)
                        for k, v, w in (("ab", a, b), ("ba", b, a), ("bc", b, c), ("cb", c, b))
                    }
                for key, (res, changed, power) in seen[sig].items():
                    put(record, key, res, cfg)
                    record[key + "_changed"] = changed
                    record[key + "_power"] = power
                assert record["ab_power"] == record["ba_power"]
                log.append(record)
        if len(info) % 10 == 0:
            print(p, len(info), model.count, flush=True)
    table("subjects.csv", info)
    table("exchange.csv", log)
    save("summary.json", dict(product=p, parents=parents(), cases=len(info), edits=len(log), calls=model.count,
                               alarms=int(alarm.sum()), checked=len(base), peak=torch.cuda.max_memory_allocated(),
                               config=cfg, references=[r["id"] for r in refs], fit=[r["id"] for r in rows[:16]]))


if __name__ == "__main__":
    with torch.inference_mode():
        run(sys.argv[1])

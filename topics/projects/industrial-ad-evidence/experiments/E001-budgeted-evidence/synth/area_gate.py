"""D13. Keep the gate and normal-pool protocol fixed; equalize support area."""

import json
from collections import defaultdict

import numpy as np
import torch

from bias.pair_score import sample_groups, summary
from common import EXPAND, OUT, PRODUCTS, parent_file, save
from synth.audit import decode
from synth.cascade import shuffled
from synth.equal_fpr import operating_point
from synth.fuse import zscores
from synth.independent import pools
from synth.train import network
from synth.visibility import aggregate
from vision.analyze import reduce


def predictions(x, runs):
    response = defaultdict(list)
    for _, run, settings in runs:
        if settings["features"] != "vision":
            continue
        mu, sd, mask = (torch.tensor(settings[k]) for k in ("mu", "sigma", "mask"))
        v = (x - mu) / sd * mask
        for target in ("position", "delta"):
            net = network()
            net.load_state_dict(
                torch.load(parent_file(run, target + "-best.pt"), map_location="cpu", weights_only=False)[
                    "net"
                ]
            )
            maps = net.eval()(v).squeeze(-1)
            for k in (2, 6):
                values = maps.topk(k).values.mean(-1).numpy()
                response[target, k].append(zscores(values))
    assert set(len(x) for x in response.values()) == {3}
    return {k: np.mean([np.mean(response[t, k], 0) for t in ("position", "delta")], 0) for k in (2, 6)}


def score_product(p, d9s, maps, h01, runs, rng, draws, null):
    _, seq, _ = pools(p)
    rows, hidden, g = sample_groups(p)
    n = len(rows)
    assert [r["id"] for r in seq[16:]] == [r["id"] for r in rows[16:] + hidden]
    ids = [r["id"] for r in seq]
    prior = json.loads(parent_file(d9s, p + "-all.json").read_text())
    protocol = json.loads(parent_file(h01, "protocol.json").read_text())
    assert protocol["ids"] == ids == prior["ids"]
    x = torch.from_numpy(np.load(parent_file(maps, p + "-672.npy")))
    mix = predictions(x, runs)
    column = protocol["channels"].index("20.raw.eight")
    heat = np.load(parent_file(h01, "maps.npy"), mmap_mode="r")[:, column]
    first = np.array(prior["scores"]["stop"])
    gate = first > 1
    shots = {"stop": first}
    for k in (2, 6):
        for name, teacher in (("b20", zscores(reduce(heat, k))), ("mix", mix[k])):
            avg = (first + teacher) / 2
            shots[f"{name}.{k}.alone"] = teacher
            shots[f"{name}.{k}.always"] = avg
            shots[f"{name}.{k}.high"] = np.where(gate, avg, first)
            if k == 2:
                for mode in ("always", "high"):
                    assert np.array_equal(shots[f"{name}.{k}.{mode}"], prior["scores"][f"{name}.{mode}"])
    neg = g["neg"]
    tiny = g["pos"][g["tiny"][g["pos"]]]
    take_neg = rng.choice(neg, (5000, len(neg)))
    take_tiny = rng.choice(tiny, (5000, len(tiny)))
    take_pairs = rng.choice(len(hidden), (5000, len(hidden)))
    gates = np.stack([rng.permutation(gate[16:n]) for _ in range(5000)])
    report = {}
    for name, v in shots.items():
        stat = report[name] = summary(v[:n], v[n:], **g)
        stat["roc05"] = float(operating_point(v[None, neg], v[None, tiny])[0])
        stat["dev_second"] = (
            int(gate[16:n].sum()) if name.endswith(".high") else n - 16 if name.endswith(".always") else 0
        )
        actual = v > stat["cut"]
        wins = v[g["ix"]] > v[n:]
        draws[name].append(
            np.stack(
                [
                    operating_point(v[take_neg], v[take_tiny]),
                    actual[take_tiny].sum(1),
                    actual[take_neg].sum(1),
                    wins[take_pairs].sum(1),
                ]
            )
        )
        if name.endswith(".high"):
            always = shots[name[:-4] + "always"]
            v_rand = np.where(gates, always[16:n], first[16:n])
            null[name].append(operating_point(v_rand[:, neg - 16], v_rand[:, tiny - 16]))
            stat.update(shuffled(gate, first, always, g, n, True))
    save(p + ".json", dict(ids=ids, scores={name: v.tolist() for name, v in shots.items()}))
    return report


@torch.inference_mode()
def main():
    d9s, j04, _ = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    maps, checks, runs = decode(json.loads(parent_file(d9s, "config.json").read_text())["parent_run_ids"])
    rng = np.random.default_rng(32749)
    draws, null = defaultdict(list), defaultdict(list)
    products = PRODUCTS + EXPAND
    tab = {p: score_product(p, d9s, maps[p], checks[p, 672], runs, rng, draws, null) for p in products}
    total = aggregate(tab, products)
    samples = {name: np.sum(draws[name], axis=0) for name in draws}
    for name, obj in total.items():
        samples[name][0] /= len(products)
        obj["roc05"] = float(np.mean([tab[p][name]["roc05"] for p in products]))
        for key in ("dev_second", "tp", "shuffle_micro", "shuffle_fp", "refit_micro", "refit_fp"):
            if key in tab[products[0]][name]:
                obj[key] = sum(tab[p][name][key] for p in products)
        if name in null:
            rand = np.mean(null[name], axis=0)
            obj["permuted"] = float(rand.mean())
            obj["permuted_range"] = np.quantile(rand, [0.025, 0.975]).tolist()
        print(
            name,
            *[
                round(obj.get(k, 0), 4)
                for k in (
                    "auc",
                    "roc05",
                    "micro",
                    "fp",
                    "win",
                    "near_win",
                    "dev_second",
                    "permuted",
                    "shuffle_micro",
                    "shuffle_fp",
                    "refit_micro",
                    "refit_fp",
                )
            ],
        )
    for row in json.loads(parent_file(j04, "summary.json").read_text())["rows"]:
        if ".independent.raw." in row["arm"]:
            other = total["stop"] if row["arm"].startswith("392.") else total[f"b20.{row['arm'][-1]}.alone"]
            assert all(row[k] == other[k] for k in ("win", "near_win", "micro", "fp"))
            assert abs(row["tiny_roc05"] - other["roc05"]) < 1e-12
    intervals = {}
    for name, sample in samples.items():
        intervals[name] = {
            ref: np.quantile(sample - samples[ref], [0.025, 0.975], axis=1).T.tolist() for ref in samples
        }
    save(
        "summary.json",
        dict(total=total, products=tab, contrasts=intervals, columns=["roc05", "micro", "fp", "win"]),
    )


if __name__ == "__main__":
    main()

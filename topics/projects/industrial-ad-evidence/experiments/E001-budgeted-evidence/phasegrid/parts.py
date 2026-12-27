"""DINO7. Order-averaged effects over the exact factorial, with fixed supports."""

import csv
from collections import defaultdict
from itertools import permutations
import numpy as np
from common import parent_file, save
from contrast.score import P
from phasegrid.score import MAIN
from scorecard import read, parents, table

METRICS = MAIN
FACTORS = ("q_detail", "r_detail", "q_count", "r_count")


def contrast(v):
    assert v.shape[0] == 16
    out = np.zeros((4, v.shape[1]))
    for order in permutations(range(4)):
        start = 0
        for i in order:
            nxt = start | (1 << i)
            out[i] += v[nxt] - v[start]
            start = nxt
    out /= 24.0
    np.testing.assert_allclose(out.sum(0), v[15] - v[0], atol=1.0e-10)
    return out


def summarize(rows):
    groups = defaultdict(list)
    for item in rows:
        key = (item["grid"], item["qimg"], item["rimg"], item["family"])
        groups[key].append(item)
        if key[-1] == "q1r1":
            diag = item["qphase"] == item["rphase"]
            groups[key[:-1] + ("same" if diag else "cross",)].append(item)
    result = {}
    for key, bag in groups.items():
        assert len(bag) == dict(low=1, q1r1=16, q4r1=4, q1r4=4, q4r4=1, same=4, cross=12)[key[-1]]
        result[key] = np.array([[float(r[f]) for f in METRICS] for r in bag])
    return result


def cell(code):
    return (
        "native" if code & 1 else "up",
        "native" if code & 2 else "up",
        f"q{4 if code&4 else 1}r{4 if code&8 else 1}",
    )


def scan(rows, side, p, averages, decomp):
    groups = summarize(rows)
    for (grid, i, j, f), v in groups.items():
        info = dict(low=side, product=p, grid=grid, qimg=i, rimg=j, family=f, arms=len(v))
        for k, name in enumerate(METRICS):
            info[name] = float(v[:, k].mean())
            if name in ("m14", "m14_hit", "micro", "fp", "patch_hit"):
                info[name + "_min"] = float(v[:, k].min())
                info[name + "_max"] = float(v[:, k].max())
        averages.append(info)
    for grid in ("coarse", "fine"):
        v = np.stack([groups[(grid, *cell(i))].mean(0) for i in range(16)])
        low = groups[grid, "low", "low", "low"][0]
        actual_low = groups["coarse", "low", "low", "low"][0]
        actual_high = groups["fine", "native", "native", "q4r4"][0]
        effects = contrast(v)
        terms = dict(
            encoder=v[0] - low,
            **dict(zip(FACTORS, effects)),
            low_grid=low - actual_low,
            high_grid=actual_high - v[15],
        )
        np.testing.assert_allclose(sum(terms.values()), actual_high - actual_low, atol=1.0e-10)
        pairs = dict(
            low_native=actual_low,
            high_native=actual_high,
            net=actual_high - actual_low,
            up_thin=v[0],
            high_thin=v[3],
            up_full=v[12],
            high_full=v[15],
            high_q_gain=v[15] - v[11],
            high_r_gain=v[15] - v[7],
            high_q_thin_ref=v[7] - v[3],
            high_r_thin_query=v[11] - v[3],
            query_detail_only=v[13] - v[12],
            reference_detail_only=v[14] - v[12],
            query_given_reference=v[15] - v[14],
            reference_given_query=v[15] - v[13],
            shared_detail=v[15] - v[12],
            matched_phase=groups[grid, "native", "native", "same"].mean(0)
            - groups[grid, "native", "native", "cross"].mean(0),
        )
        for k, metric in enumerate(METRICS):
            vals = {name: float(x[k]) for name, x in {**pairs, **terms}.items()}
            decomp.append(dict(low=side, product=p, grid=grid, metric=metric, **vals))


def main():
    avg = []
    d = []
    pairs = []
    sources = {}
    for job in parents():
        cfg = read(job)
        side = cfg["side"]
        assert side not in sources
        sources[side] = job
        macro = list(csv.DictReader(parent_file(job, "macro.csv").open()))
        items = list(csv.DictReader(parent_file(job, "products.csv").open()))
        for sample in ("six", *P):
            rows = macro if sample == "six" else [r for r in items if r["product"] == sample]
            assert len(rows) == 202
            scan(rows, side, sample, avg, d)
        for r in csv.DictReader(parent_file(job, "effects.csv").open()):
            if r["qphase"] == "all" and r["rphase"] == "all":
                pairs.append(r)
    overall = [r for r in d if r["product"] == "six"]
    terms = "encoder q_detail r_detail q_count r_count shared_detail high_q_gain high_r_gain matched_phase".split()
    for r in overall:
        if r["metric"] not in ("m14", "m14_hit"):
            continue
        parts = [
            v for v in d if v["product"] != "six" and all(r[k] == v[k] for k in ("low", "grid", "metric"))
        ]
        assert len(parts) == 6
        for name in terms:
            a = np.array([v[name] for v in parts])
            assert abs(a.mean() - r[name]) < 1.0e-10
            omit = (a.sum() - a) / 5
            r[name + "_min"] = omit.min()
            r[name + "_max"] = omit.max()
            r[name + "_pos"] = int((a > 1.0e-10).sum())
    keep = lambda rows, flag: [r for r in rows if (r["product"] == "six") == flag]
    for name, v in (
        ("average", keep(avg, True)),
        ("product_average", keep(avg, False)),
        ("parts", overall),
        ("product_parts", keep(d, False)),
        ("paired", pairs),
    ):
        table(name + ".csv", v)
    save(
        "summary.json",
        dict(
            index=sources,
            order=24,
            factors=FACTORS,
            design="Mean metrics over fixed phase arms. Same and cross denote equal or unequal query and reference offsets.",
            bridge="Match low-native output grid, compare low to upsampled thin. Four-factor high factorial. Change to high-native grid.",
            uncertainty="Leave one whole product out. No independent product evaluation.",
        ),
    )


if __name__ == "__main__":
    main()

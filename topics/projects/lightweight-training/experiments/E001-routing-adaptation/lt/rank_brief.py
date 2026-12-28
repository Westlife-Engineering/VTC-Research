"""Paired visibility controls, direct questions only, one record per dev/arm."""
import argparse
import csv
from io import StringIO

from .records import EXP, REGISTER, labels, read, digest


def collect(d):
    rec = read(REGISTER / (d.name + ".json"))
    p = d / "score"
    assert rec["kind"] == "score-only" and rec["status"] == "passed"
    assert digest(d / "evidence.json") == rec["evidence"][0]["sha256"]
    assert digest(p / "summary.json") == read(d / "evidence.json")["score/summary.json"]["sha256"]
    s = read(p / "summary.json")
    dev, = rec["split"]
    assert s["panel"] == dict(name=dev, groups=192, shot=1)
    names = {a["arm"] for a in s["arms"] if a["greedy_conflicts"] == 0}
    assert len(names) == len(s["arms"]) > 0

    def table(stem, x, y):
        f = p / (stem + ".csv")
        assert digest(f) == s["outputs"][f.name]
        data = {}
        with f.open() as stream:
            for r in csv.DictReader(stream):
                assert r["dev"] == dev and r["pair_source"] == "direct" and r["arm"] in names
                key = (r["arm"], r[x], r[y])
                assert key not in data
                data[key] = r
        return data

    order = table("order", "subset", "metric")
    pairs = table("pairs", "subset", "metric")
    auc = table("auroc", "mode", "negative")
    cal = table("thresholds", "mode", "target")
    for arm in sorted(names):
        row = dict(label=rec["label"], run=d.name, panel=dev, arm=arm)
        for t, n, fields in (
                (order, 192, ("original_ok", "reverse_ok", "both_ok", "semantic_flip",
                              "original_invalid", "reverse_invalid")),
                (pairs, 43, ("four_ok", "mean_rank_win", "mean_rank_tie"))):
            for key in fields:
                v = t[arm, "all", key]
                assert int(v["n"]) == n
                row[key] = int(v["count"])
        for mode in ("original", "reverse", "mean"):
            for group in ("normal", "invisible", "both"):
                a = auc[arm, mode, group]
                assert (int(a["n_pos"]), int(a["n_neg"])) == (96, 96 if group == "both" else 48)
                row[f"{mode}_{group}_auc"] = round(float(a["auroc"]), 8)
        for target in ("5%", "10%"):
            a = cal[arm, "mean", target]
            assert [int(a[g+"_n"]) for g in ("cal", "visible", "normal", "invisible")] == [480, 96, 48, 48]
            for field in ("threshold", "cal_alarms", "visible_alarms", "normal_alarms", "invisible_alarms"):
                row[f"mean{target[:-1]}_{field}"] = a[field]
        yield row


def write(out, inputs):
    rows = [r for d in labels(*inputs) for r in collect(d)]
    assert len({(r["run"], r["arm"]) for r in rows}) == len(rows) > 0
    data = StringIO()
    w = csv.DictWriter(data, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    f = EXP / "results" / (out + ".csv")
    if f.exists():
        assert f.read_bytes() == data.getvalue().encode()
    else:
        with f.open("x") as stream:
            stream.write(data.getvalue())
    print(f.name, len(rows), digest(f))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out")
    cli.add_argument("inputs", nargs="+")
    a = cli.parse_args()
    write(a.out, a.inputs)

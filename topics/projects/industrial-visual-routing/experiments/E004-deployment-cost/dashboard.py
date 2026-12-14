"""Offline aggregate browser. Sources are checksummed tables, never example paths or images."""

from __future__ import annotations
from analysis_core import verified_file
from shared.evidence import parentruns, IND, digest, R, load, atomic
from shared.statistics_utils import read
from pathlib import Path
import json, math, sys, os, subprocess

READING = [
    "verified",
    "analog",
    "digital",
    "point",
    "no_point",
    "leading",
    "short",
    "mid",
    "tall",
    "cross_block",
    "same_block",
    "point_cross",
    "point_inside",
    "excluding_dev_values",
    "unflagged_clusters",
]
DEFECT = [
    "positive",
    "micro",
    "larger",
    "micro_low",
    "low_contrast",
    "medium_contrast",
    "high_contrast",
    "cross_block",
    "same_block",
    "scratch_proxy",
    "normal",
    "high_texture",
    "middle_texture",
    "low_texture",
    "highlight",
]
COMPARE = {
    "D",
    "A",
    "B",
    "N",
    "V",
    "L",
    "Q",
    "UP",
    "LP",
    "UD",
    "Z",
    "Z616",
    "Z308",
    "Z448",
    "B128",
    "N128",
    "L128",
    "UP252",
    "LP252",
    "UD252",
}
SUMMARY = (
    "k n_input n verified correct edits chars cer numeric valid n_point miss shift spurious "
    "n_leading leading_correct pos neg tp fp recall fpr ap dense_recall dense_fpr dense_tp dense_fp"
).split()
METRICS = ["ttft", "e2e", "decision", "peak"]


def compact(row, cols):
    dst = {}
    for key in cols:
        raw = row.get(key)
        if raw in ("", None, "NA"):
            continue
        x = float(raw)
        assert math.isfinite(x)
        dst[key] = int(x) if x.is_integer() else round(x, 8)
    return dst


def source(stats, source, scale, points):
    def table(name):
        return read(verified_file(stats, f"{source}/{name}.csv"))

    main = "exact" if source == "TRODO" else "auroc"
    unit = "verified" if source == "TRODO" else "all"
    slices = READING if source == "TRODO" else DEFECT
    summary = table("quality")
    arms = {}
    for r in summary:
        a = r["arm"]
        assert a not in arms and (r["scale"], r["source"]) == (scale, source)
        arms[a] = dict(
            **compact(r, SUMMARY), score=round(float(r[main]), 8), parts={}, effects={}, times={}
        )
    for r in table("marginal"):
        if r["metric"] == main:
            q = arms[r["arm"]]
            assert abs(q["score"] - float(r["value"])) < 1e-7
            q.update(compact(r, ["low", "high", "valid_reps"]))
    for r in table("slices"):
        if r["slice"] in slices:
            arms[r["arm"]]["parts"][r["slice"]] = compact(
                r, "n ok groups coverage zero point_coverage half target_images".split()
            )
    for r in table("paired"):
        if r["metric"] == main and r["arm"] in arms and r["reference"] in COMPARE:
            a, b = r["arm"], r["reference"]
            if (
                b != "D"
                and (a, b)
                not in {
                    ("C", "B"),
                    ("C", "A"),
                    ("C", "L"),
                    ("Q", "N"),
                    ("Q", "V"),
                    ("V", "N"),
                    ("UD", "UP"),
                    ("LD", "LP"),
                    ("LD", "UD"),
                    ("LP", "UP"),
                    ("C128", "B128"),
                    ("C128", "L128"),
                    ("Q128", "N128"),
                    ("UD252", "UP252"),
                    ("LD252", "LP252"),
                    ("LD252", "UD252"),
                    ("LP252", "UP252"),
                }
                and not b.startswith("Z")
            ):
                continue
            assert abs((arms[a]["score"] - arms[b]["score"]) - float(r["value"])) < 2e-7
            arms[a]["effects"][b] = compact(r, ["value", "low", "high", "primary", "valid_reps"])
    for r in table("transitions"):
        q = arms[r["arm"]]
        if r["slice"] == unit and r["reference"] in q["effects"]:
            f = q["effects"][r["reference"]]
            f.update(compact(r, "n loss gain both_right both_wrong".split()))
            assert f["n"] == sum(f[x] for x in ["loss", "gain", "both_right", "both_wrong"])
        if r["reference"] == "D" and r["slice"] in q["parts"]:
            sub = q["parts"][r["slice"]]
            assert sub["n"] == int(r["n"]) and sub["ok"] == int(r["gain"]) + int(r["both_right"])
            sub.update(compact(r, ["gain", "loss"]))
    for p in points:
        if p["scale"] == scale and p["source"] == source:
            a = p["arm"]
            item = arms[a]
            assert abs(float(p["score"]) - item["score"]) < 1e-7
            v = compact(p, ["ids"])
            for key in METRICS:
                if p.get(key):
                    v[key] = dict(
                        **compact(
                            p,
                            [
                                key,
                                "efficient_" + key,
                                key + "_low",
                                key + "_high",
                                key + "_forward",
                                key + "_reverse",
                            ],
                        ),
                        by=p["dominators_" + key],
                    )
            item["times"][p["scope"]] = v
    for a, q in arms.items():
        assert q["valid_reps"] > 0 and q["parts"] and all("gain" in v for v in q["effects"].values())
        if a != "D":
            assert "D" in q["effects"]
            assert all("loss" in v for v in q["parts"].values())
        if q["times"]:
            assert set(q["times"]) == ({"pooled"} if main == "exact" else {"pooled", source})
    return arms


def render(data, template, html):
    text = template.read_text()
    assert text.count("/*REPLACE_DATA*/") == 1
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    assert "http" not in payload and "</" not in payload
    out = text.replace("/*REPLACE_DATA*/", payload)
    html.write_text(out)
    assert "file://" not in out and "https://" not in out


def browser(html, out):
    env = dict(
        os.environ,
        HOME=str(R / "browser-home"),
        XDG_CACHE_HOME=str(R / "browser-home/cache"),
        PLAYWRIGHT_BROWSERS_PATH=str(R / "browsers"),
        PYTHONPATH="",
        CUDA_VISIBLE_DEVICES="",
    )
    subprocess.run(
        [
            str(R / "viewer/bin/python"),
            str(Path(__file__).with_name("check_browser.py")),
            str(html),
            str(out),
        ],
        check=True,
        env=env,
    )
    return load(out / "browser.json")


def main():
    out = Path(sys.argv[1])
    stats7, stats3, fronts, recalc = parentruns()
    controls = load(verified_file(recalc, "verification.json"))
    assert controls["mismatches"] == 0 and controls["fronts"] == digest(fronts / "complete.json")
    cfg = load(out.parent / "config.json")
    template = Path(os.environ["E4"]) / "compare.html"
    assert digest(template) == cfg["files"][str(template)]
    points = read(verified_file(fronts, "points.csv"))
    input_files = {
        load(p / "config.json")["tag"]: {"run": p.name, "sha": digest(p / "complete.json")}
        for p in parentruns()
    }
    data = {"proofs": input_files, "sets": {}}
    total = 0
    for stats, scale in [(stats7, "7B"), (stats3, "3B")]:
        for d in IND:
            arms = source(stats, d, scale, points)
            data["sets"][scale + d] = arms
            total += len(arms)
    path = out / "compare.html"
    render(data, template, path)
    v = browser(path, out)
    assert v["arms"] == total and v["external"] == 0 and v["errors"] == []
    atomic(
        out / "dashboard.json",
        dict(**v, proofs=input_files, sha=digest(path), bytes=path.stat().st_size),
    )
    print(v, flush=True)


if __name__ == "__main__":
    main()

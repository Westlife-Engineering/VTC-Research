"""Bundle the matched-program tables into an aggregate-only offline explorer."""

from __future__ import annotations
import json, sys, os, subprocess
from pathlib import Path
from shared.evidence import digest, atomic, load, R, parentruns, IND
from timing_health import labels
from audit_timing import rows


def number(value):
    return float(value) if any(k in value for k in (".", "E", "e")) else int(value)


def collect(comparison, s3, s7):
    all_costs = rows(comparison, "ratios")
    scores = {}
    drift = {}
    times = {}
    for run in (s3, s7):
        for rec in rows(run, "quality"):
            key = rec["scale"], rec["source"], rec["arm"]
            group = scores.setdefault(key, {})
            assert rec["metric"] not in group
            group[rec["metric"]] = {
                k: number(rec[k]) for k in ("eager", "sdpa", "delta", "delta_low", "delta_high")
            }
        for rec in rows(run, "drift"):
            if rec["scope"] != "all" or rec["split"] != "test":
                continue
            key = rec["scale"], rec["source"], rec["arm"]
            assert key not in drift
            drift[key] = {
                k: number(rec[k])
                for k in (
                    "n",
                    "mean_replaced",
                    "mean_jaccard",
                    "ids_changed",
                    "loss",
                    "gain",
                    "fix_fn",
                    "fix_fp",
                    "add_fn",
                    "add_fp",
                )
                if rec.get(k)
            }
    assert scores.keys() == drift.keys() and len(scores) == 80
    for rec in all_costs:
        if int(rec["fixed"]) or rec["metric"] not in ("ttft", "decision", "e2e", "peak"):
            continue
        group = times.setdefault((rec["scale"], rec["task"], rec["arm"]), {})
        assert rec["metric"] not in group
        group[rec["metric"]] = {k: number(rec[k]) for k in ("eager", "sdpa")}
    out = {}
    for s in ("3B", "7B"):
        out[s] = {}
        for d in IND:
            task = "reading" if d == "TRODO" else "defect"
            out[s][d] = []
            for a in labels(s):
                key = s, d, a
                c = (
                    times[s, task, a]
                    if a != "D"
                    else {k: dict(eager=1, sdpa=1) for k in times[s, task, "C"]}
                )
                assert len(c) == (3 if d == "TRODO" else 4) and len(scores[key]) == 4
                out[s][d].append(dict(a=a, c=c, q=scores[key], drift=drift[key]))
    return out


def render(doc, template, html):
    page = template.read_text()
    assert page.count("/*REPLACE_DATA*/") == 1
    blob = json.dumps(doc, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    assert "http" not in blob and "</" not in blob and "/home" not in blob
    html.write_text(page.replace("/*REPLACE_DATA*/", blob))


def browser(html):
    env = dict(
        os.environ,
        HOME=str(R / "browser-home"),
        XDG_CACHE_HOME=str(R / "browser-home/cache"),
        PLAYWRIGHT_BROWSERS_PATH=str(R / "browsers"),
        PYTHONPATH="",
        CUDA_VISIBLE_DEVICES="",
    )
    return json.loads(
        subprocess.check_output(
            [
                str(R / "viewer/bin/python"),
                str(Path(__file__).with_name("check_backend_view.py")),
                str(html),
            ],
            text=True,
            env=env,
        )
    )


def main():
    root = Path(sys.argv[1])
    template = Path(os.environ["E4"]) / "backend.html"
    cfg = load(root.parent / "config.json")
    assert cfg["files"][str(template)] == digest(template)
    proofs = {load(p / "config.json")["tag"]: digest(p / "complete.json") for p in parentruns()}
    html = root / "compare.html"
    sets = collect(*parentruns())
    render(dict(sets=sets, proofs=proofs), template, html)
    result = browser(html)
    result.update(proofs=proofs, sha=digest(html), size=html.stat().st_size)
    atomic(root / "summary.json", result)
    print(result)


if __name__ == "__main__":
    main()

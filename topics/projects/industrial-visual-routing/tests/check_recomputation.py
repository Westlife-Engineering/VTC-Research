"""Independent timing summaries, deliberately nonconstant paired effects. CPU only."""

from collections import defaultdict
from pathlib import Path
import tempfile
from check_pairs import TestFormal, paired
import timing_results as measured
import audit_timing as rebuilt


def main(root):
    TestFormal.setUpClass()
    fixture = TestFormal()
    t = defaultdict(list)
    for task in ["defect", "reading"]:
        job = paired(0, "C", task, "main", fixture.table)
        items = fixture.generated(job)
        for seq, r in enumerate(items):
            x = (seq % 17) * 0.07
            r.update(
                gpu="fixture",
                text=20,
                raw="a",
                rows=224,
                index=204,
                visual=576,
                before=dict(
                    limit_mw=350000,
                    reasons=0,
                    temperature=56,
                    sm=1850,
                    memclock=2800,
                    power_mw=307000,
                    load1=8,
                    utilization=77,
                ),
            )
            r["after"] = r["before"]
            r["ttft"] += x
            r["e2e"] += 8 * x
            r["decision"] += 1 + x
        for n in (0, 1, 16, 64):
            test = [r for r in items if not r["warm"] and r["fixed"] == n]
            for scope, part in measured.group_filter(test, task, n):
                meta = dict(arm="C", scale="7B", fixed=n, suite="main", scope=scope, task=task)
                measured.phase_rows(meta, part, t)
                measured.pair_time(meta, part, fixture.refs, t)
                t["input"].append(((task, "C", n, scope), part))
    idx = "task arm fixed scope".split()
    keys = {
        "natural": idx,
        "fixed": idx,
        "memory": idx + ["phase", "measured"],
        "distribution": idx + ["phase", "measured", "metric"],
        "timing_pairs": idx + ["metric"],
    }
    d = root / "outputs"
    d.mkdir()
    c = root / "config.json"
    c.write_text("{}")
    sources = {}
    for name in keys:
        path = d / (name + ".csv")
        measured.write(path, t[name])
        sources["outputs/" + path.name] = dict(bytes=path.stat().st_size, sha=rebuilt.sha(path))
    measured.atomic(root / "complete.json", dict(config=rebuilt.sha(c), outputs=sources))
    tables = {k: rebuilt.Index(root, k, v) for k, v in keys.items()}
    for key, rows in t["input"]:
        rebuilt.scores(tables, "7B", "main", key, rows, fixture.refs["cases"])
    for t in tables.values():
        t.finish()
    print("PASS generated CPU-only checks", dict(rebuilt.VERIFIED))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=measured.R / "tmp") as tmp:
        main(Path(tmp))

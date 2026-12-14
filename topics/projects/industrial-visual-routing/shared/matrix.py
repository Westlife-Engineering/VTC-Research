"""Crosswalk protocol cells to accepted sources. Retain failed attempts separately."""

from shared.verify_archive import *
from shared.holdout import check_seal, build, verify


def family(k, a):
    if k == "3B":
        return "P1", "M2_3B"
    if a in MAIN:
        return "P0", "M1"
    if a in M2:
        return "P1", "M2_128"
    if a in M3:
        return "P1", "M3"
    if a in M4:
        return "P2", "M4_signals"
    if a in PRESSURE:
        return "P2", "M4_pressure"
    if a in EXTEND:
        return "P2", "M4_252"
    assert a == "Z616"
    return "P0", "equal_time"


def cell(
    e,
    tier,
    question,
    scale,
    ds,
    split,
    arm,
    count,
    raw,
    scored,
    file,
    detail="",
    label=None,
    unit="predictions",
):
    op = spec(label or arm)
    assert file.is_file() and count > 0
    return dict(
        experiment=f"E{e:03}",
        tier=tier,
        question=question,
        scale=scale,
        source=ds,
        split=split,
        arm=arm,
        side=op.side,
        input_visual=op.n,
        visual_after=op.k,
        full_layers_before=op.depth if op.k != op.n else "",
        items=count,
        unit=unit,
        status="passed",
        raw=raw,
        analysis=scored,
        table=str(file.relative_to(T)),
        detail=detail,
    )


def early():
    r = []

    def table(i, name):
        return EXP[i] / "results" / (name + ".csv")

    for f in ("public", "pressure"):
        p = table(1, f)
        for v in read(p):
            d = v["source"]
            c = v["arm"]
            if f == "public":
                k = {"576": "D", "192": "C", "64": "C64"}[c]
                r.append(
                    cell(
                        1,
                        "P0",
                        "R1",
                        "7B",
                        d,
                        {"POPE": "adversarial", "MMBench": "en_dev", "TextVQA": "val"}[d],
                        c,
                        int(v["n"]),
                        "replay",
                        "score1a",
                        p,
                        "release path",
                        k,
                    )
                )
            elif c not in ("D", "C"):
                r.append(
                    cell(
                        1,
                        "P2",
                        "M4_pressure",
                        "7B",
                        d,
                        "adversarial",
                        c,
                        int(v["n"]),
                        "pressure",
                        "pressurescore",
                        p,
                        "C64 cross-check against R1" if c == "C64" else "",
                    )
                )
    for m in ["r2pilot", "ocr", "ocrstack", "ocrvqa", "ocrkit"]:
        pilot = m == "r2pilot"
        path = table(2, ("pilot" if pilot else m) + "_scores")
        for v in read(path):
            r.append(
                cell(
                    2,
                    "P0",
                    "R2" if m == "ocr" else "R2_checks",
                    "7B",
                    v["source"],
                    "dev" if pilot else "test_v1",
                    v["arm"],
                    int(v["n"]),
                    m,
                    "scorepilot" if pilot else "score" + m,
                    path,
                    "pilot" if pilot else "working-point transfer, paper gap retained",
                )
            )
    for f in ("dev_summary", "dev_general"):
        path = table(3, f)
        for v in read(path):
            d = v["source"]
            a = v["arm"]
            scale = v.get("scale", "7B")
            raw = "dev7b" if scale == "7B" else "hi3" if a in GEOMETRY else "dev3"
            cfg = load(idrun(raw) / "config.json")
            assert any(j["source"] == d and a in j["labels"] for j in cfg["jobs"])
            tier, question = (
                ("P2", "geometry")
                if a in GEOMETRY
                else (
                    family(scale, a)
                    if a not in ORACLE + DIAG + ["Wrong"]
                    else ("P1" if "g9" in a else "P0", "controls")
                )
            )
            detail = (
                "reviewed annotations and swap exclusions in corrected_dev.csv"
                if d == "TRODO"
                else "development only"
            )
            r.append(
                cell(3, tier, question, scale, d, "dev", a, int(v["n"]), raw, "devfinal", path, detail)
            )
    for v in read(table(4, "iso_summary")):
        if v["block"] != "all" or v["task"] != "all":
            continue
        r.append(
            cell(
                4,
                "P0",
                "iso",
                "7B",
                "balanced",
                "dev",
                v["arm"],
                int(v["n"]),
                "iso7 iso7b",
                "isochoose",
                table(4, "iso_summary"),
                "96 images, two orders",
                unit="measured requests",
            )
        )
    return r


def industrial():
    r = []
    locked = check_seal()
    for m in ("7B", "3B"):
        s = m[0]
        for split in ("cal", "test"):
            tag = split + s
            cfg = verify_config(idrun(tag))
            assert cfg["kind"] == split and cfg["scale"] == m
            assert verify(m, split, cfg["jobs"]) == digest(LOCK)
            group = locked["matrices"][m][split]
            for d, arms in group["labels"].items():
                by = load(checked_source("score" + tag, d + ".checks.json"))["arms"]
                n = len(prepared(d, split))
                table = (
                    EXP[3]
                    / "results"
                    / m
                    / d
                    / ("quality.csv" if split == "test" else "thresholds.csv")
                )
                rows = read(table)
                assert set(arms) == set(by) == {z["arm"] for z in rows}
                for a in arms:
                    assert by[a]["n"] == n == sum(int(v["n"]) for v in rows if v["arm"] == a)
                    tier, key = family(m, a)
                    r.append(
                        cell(
                            3,
                            tier,
                            key,
                            m,
                            d,
                            split,
                            a,
                            n,
                            tag,
                            "stats" + s if split == "test" else "score" + tag,
                            table,
                            "normal only"
                            if split == "cal"
                            else "all images, sub-denominators in table",
                        )
                    )
    assert len([v for v in r if v["split"] == "test"]) == 165
    assert sum(x["items"] for x in r) == 724842
    return r


def timings(sdpa=False):
    r = []
    root = EXP[4] / "results"
    if sdpa:
        root = root / "sdpa"
    for m in ("7B", "3B"):
        for suite, tag in (("main", "bench"), ("segments", "split")):
            table = root / m / suite / "decisions.csv"
            seen = set()
            for v in read(table):
                if v["included"] != "1":
                    continue
                assert v["status"] == "clean"
                key = v["task"], v["arm"], int(v["fixed"])
                assert key not in seen
                seen.add(key)
                task, a, n = key
                count = (int(v["n"]) - int(v["warm"])) // 2
                assert count == (200 if suite == "main" else 100)
                tier, _ = family(m, a)
                r.append(
                    cell(
                        4,
                        tier,
                        suite,
                        m,
                        task,
                        "force" + str(n) if n else "natural",
                        a,
                        count,
                        v["tag"],
                        ("sd" if sdpa else "") + tag + m[0],
                        table,
                        "D paired, same UUID and PID, warm-up excluded",
                        unit="measured requests per arm",
                    )
                )
            assert len(seen) == (14 if m == "7B" else 4) * 2 * (4 if suite == "main" else 1)
    assert len(r) == 180 and sum(v["items"] for v in r) * 2 == 64800
    return r


def supplemental():
    out = []
    for k in ("3", "7"):
        table = EXP[4] / "results/sdpa" / (k + "B") / "drift.csv"
        for row in read(table):
            if row["scope"] != "all":
                continue
            split = row["split"]
            out.append(
                cell(
                    4,
                    "diagnostic",
                    "quality",
                    k + "B",
                    row["source"],
                    split,
                    row["arm"],
                    int(row["n"]),
                    "sd" + split + k,
                    "sdscore" + k,
                    table,
                    "fresh SDPA calibration and evaluation",
                )
            )
    assert len(out) == 140 and sum(q["items"] for q in out) == 366700
    out += timings(True)
    path = EXP[2] / "results/ocrsdpa_scores.csv"
    for v in read(path):
        out.append(
            cell(
                2,
                "diagnostic",
                "R2_attention",
                "7B",
                v["source"],
                "test_v1",
                v["arm"],
                int(v["n"]),
                "ocrsdpa",
                "scoreocrsdpa",
                path,
                "same archived R2 worker switching the attention backend",
            )
        )
    assert len(out) == 325
    for q in out:
        q["backend"] = "sdpa"
        q["tier"] = "diagnostic"
    return out


def check(items):
    runs, _ = registrations()
    by = {r["tag"]: r for r in runs.values() if "tag" in r}
    keys = set()
    for x in items:
        for tag in [*x["raw"].split(), x["analysis"]]:
            assert by[tag]["status"] == "passed"
        k = tuple(x[f] for f in ["experiment", "question", "scale", "source", "split", "arm", "raw"])
        assert k not in keys, k
        keys.add(k)
    return dict(
        cells=len(items),
        by_question=dict(Counter(v["question"] for v in items)),
        by_tier=dict(Counter(v["tier"] for v in items)),
    )


if __name__ == "__main__":
    subset = "--partial" in sys.argv
    items = early()
    if not subset:
        items += industrial() + timings()
    summary = check(items)
    if not subset:
        write_csv(OUT / "cells.csv", items)
        atomic(OUT / "cells.json", summary)
        more = supplemental()
        supplemental_summary = check(more)
        write_csv(OUT / "cells-sdpa.csv", more)
        atomic(OUT / "cells-sdpa.json", supplemental_summary)
        print(supplemental_summary)
    print(summary)

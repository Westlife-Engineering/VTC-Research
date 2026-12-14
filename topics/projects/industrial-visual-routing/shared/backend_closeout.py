"""Publish the backend sensitivity separately so primary tables and scopes remain immutable."""

from shared.publish_final import (
    EXP,
    R,
    BOTH,
    IND,
    DEF,
    checked_source,
    get_outputs,
    publish,
    finalize,
    ref,
    metric,
    digest,
    verify_config,
    idrun,
    read,
    load,
    sys,
)


def quality(tag):
    e = EXP[4]
    guard = load(checked_source(tag, "summary.json"))
    scale = guard["scale"]
    base = "sdpa/" + scale + "/"
    assert guard["backend"] == "sdpa" and guard["references"] == 220 and not guard["input_mismatch"]
    assert set(guard["tables"]) == {"quality", "cutoffs", "drift"}
    docs = [publish(tag, 4, "summary.json", base + "scores.json")]
    tabs = {}
    for label, n in guard["tables"].items():
        name = label + ".csv"
        p = publish(tag, 4, name, base + name)
        docs.append(p)
        t = read(p)
        assert len(t) == n and all(v["scale"] == scale for v in t)
        tabs[label] = t
    for split in ("cal", "test"):
        c = "sd" + split + scale[0]
        run = idrun(c)
        cfg = verify_config(run)
        assert cfg["kind"] == "sdpa_" + split and cfg["scale"] == scale and cfg["backend"] == "sdpa"
        assert load(run / "complete.json")["predictions"] == guard["totals"][split]
        items = [r for r in tabs["drift"] if r["scope"] == "all" and r["split"] == split]
        assert sum(int(x["n"]) for x in items) == guard["totals"][split]
        assert len(items) == len(guard["arms"]) * (3 if split == "cal" else 4)
        finalize(
            c,
            4,
            "evaluation",
            [e / "SDPA.md", e / "results" / base / "drift.csv"],
            dict(
                backend="sdpa",
                calibration=split == "cal",
                protocol=guard["protocol"],
                same_image_inputs=True,
                arms=guard["arms"],
                cells=len(items),
                prediction_pairs=guard["totals"][split],
            ),
            scales=[scale],
            ds=DEF if split == "cal" else IND,
        )
    source = ref(e / "results" / base / "quality.csv")
    metrics = []
    for r in tabs["quality"]:
        assert int(r["valid"]) == guard["reps"] and int(r["n_scored"]) > 0
        for field in ("sdpa", "delta", "vs_D", "effect_change"):
            name = {
                "sdpa": "",
                "delta": "_minus_eager",
                "vs_D": "_minus_sdpa_dense",
                "effect_change": "_interaction",
            }[field]
            metrics.append(
                metric(
                    r["source"],
                    "test",
                    scale + ".sdpa." + r["arm"],
                    r["metric"] + name,
                    r[field],
                    "ratio",
                    source,
                )
            )
    finalize(
        tag,
        4,
        "analysis",
        [e / "SDPA.md", *docs],
        dict(backend_scores=guard),
        metrics=metrics,
        scales=[scale],
    )


def output(tag):
    if tag.startswith("sdaudit"):
        p = publish(tag, 4, "audit.json", "sdpa/" + tag[-1] + "B/audit.json")
        r = load(p)
        assert not r["mismatches"] and r["rebuilt"]["timed"] == {"3B": 14400, "7B": 50400}[r["scale"]]
        finalize(tag, 4, "analysis", [p], dict(rebuilt=r), scales=[r["scale"]])
        return
    assert tag in (
        "backends",
        "backendfig",
        "kernels",
        "sdstability",
        "sdview",
        "driftcheck",
        "exactcuts",
        "caluncert",
        "hostload",
        "microvis",
    )
    folder = {
        "sdstability": "sdpa/robustness/",
        "driftcheck": "sdpa/diagnostics/",
        "exactcuts": "sdpa/calibration/",
        "caluncert": "sdpa/calibration/",
        "hostload": "sdpa/concurrency/",
        "microvis": "sdpa/micro/",
        "backends": "sdpa/",
        "sdview": "sdpa/",
        "backendfig": "figures/",
        "kernels": "sdpa/profile/",
    }[tag]
    docs = []
    info = load(checked_source(tag, "summary.json"))
    for f in sorted(get_outputs(tag)):
        if tag == "driftcheck" and f == "samples.jsonl.gz":
            checked_source(tag, f)
            continue
        assert (
            f.endswith((".png", ".csv"))
            or f == "summary.json"
            or (f == "compare.html" and tag == "sdview")
        )
        if f.endswith(".csv"):
            items = read(checked_source(tag, f))
            assert not {"id", "raw", "image", "sha", "gold", "generated_ids"} & set(items[0])
        docs.append(
            publish(
                tag,
                4,
                f,
                folder
                + (
                    {
                        "sdview": "explorer.json",
                        "backendfig": "backend-plots.json",
                        "caluncert": "uncertainty.json",
                    }.get(tag, f)
                    if f == "summary.json"
                    else f
                ),
            )
        )
    if tag == "caluncert":
        assert info["entries"] == 360 and info["matched_fixed_intervals"] == 120
        assert info["reps"] == 2000 and info["point_mismatches"] == 0
    if tag == "exactcuts":
        assert info["thresholds"] == 1628 and info["tests"] == 287694 and info["mismatches"] == 0
        assert info["calibration"] == 674136
    if tag == "driftcheck":
        assert info["native_checks"] == 880 and info["crossed_predictions"] == 9216
        assert not any(
            info[k] for k in ("input_mismatches", "tower_mismatches", "explicit_disagreements")
        )
        parents = load(idrun(tag) / "config.json")["parents"]
        assert len(parents) == 6
        observed = set()
        for rid in parents[:4]:
            q = verify_config(R / rid)
            assert idrun(q["tag"]) == R / rid and q["kind"] == "backend_diagnostic"
            observed.add((q["scale"], q["backend"]))
            cross = sum(j["predictions"] for j in q["jobs"] if j["cross"])
            total = sum(len(j["native"]) for j in q["jobs"])
            assert total == 220 and cross == (4608 if q["scale"] == "7B" else 0)
            finalize(
                q["tag"],
                4,
                "evaluation",
                [EXP[4] / "DRIFT.md", EXP[4] / "results/sdpa/diagnostics/native.csv"],
                dict(
                    untimed=True,
                    native_images=total,
                    language=q["backend"],
                    crossed=cross,
                    protocol=info["protocol"],
                    explicit_disagreements=0,
                ),
                scales=[q["scale"]],
                ds=IND,
            )
        assert len(observed) == 4
        table = EXP[4] / "results/sdpa/diagnostics/quality.csv"
        metrics = [
            metric(
                r["source"],
                "test",
                "7B.posthoc_dense." + r["path"],
                r["metric"],
                r["value"],
                "ratio",
                ref(table),
            )
            for r in read(table)
        ]
        finalize(tag, 4, "analysis", docs, dict(summary=info), metrics=metrics, scales=BOTH)
        return
    if tag == "microvis":
        assert info["raw_selection_checks"] == 19200 and info["matched_predictions"] == 2162 * 31
        assert info["cohort"]["miss"] == 249 and info["cohort"]["still"] == 221
        finalize(tag, 4, "analysis", docs, dict(summary=info), scales=BOTH, ds=["VisA"])
        return
    if tag == "hostload":
        assert (
            info["accepted_per_condition"] == 2400
            and not info["prediction_mismatches"]
            and info["effects"] == 72
        )
        table = EXP[4] / "results/sdpa/concurrency/decisions.csv"
        rows = read(table)
        assert info["parents"] == load(idrun(tag) / "config.json")["parents"][2:]
        assert len(rows) == 6 + info["rejected_pairs"] and sum(int(r["included"]) for r in rows) == 6
        for rid in info["parents"]:
            cfg = verify_config(R / rid)
            assert cfg["kind"] == "host_control" and cfg["card"] == [4, info["uuid"]]
            group = [r for r in rows if r["tag"] == cfg["tag"]]
            assert sum(int(r["n"]) for r in group) == load(R / rid / "complete.json")["predictions"]
            finalize(
                cfg["tag"],
                4,
                "evaluation",
                [EXP[4] / "CONCURRENCY.md", table],
                dict(
                    capture_complete=True,
                    decision_table=ref(table),
                    supplementary=True,
                    backend=cfg["backend"],
                    eligible=sum(int(r["included"]) for r in group),
                    mask=232,
                    prediction_mismatches=0,
                ),
                scales=["3B"],
                ds=[d for d in IND if d != "TRODO"],
            )
        finalize(
            tag,
            4,
            "analysis",
            docs,
            dict(summary=info),
            scales=["3B"],
            ds=[d for d in IND if d != "TRODO"],
        )
        return
    if tag == "kernels":
        assert info["traces"] == info["matched_warm_prefixes"] == 16
        assert info["formal_pid_overlap"] == 0 and info["probe_workers"] == 4
        stages = read(checked_source(tag, "stages.csv"))
        parents = load(idrun(tag) / "config.json")["parents"]
        assert {r["run"] for r in stages} == set(parents) and len(parents) == 4
        for rid in parents:
            q = verify_config(R / rid)
            assert q["kind"] == "profile" and q["worker"] == "bench.kernel_worker"
            assert idrun(q["tag"]) == R / rid
            a = [r for r in stages if r["run"] == rid]
            assert len(a) == 16 and len({r["trace_hash"] for r in a}) == 4
            assert {(r["scale"], r["backend"]) for r in a} == {(q["scale"], q["backend"])}
            assert len({r["pid"] for r in a}) == 1
            finalize(
                q["tag"],
                4,
                "evaluation",
                [EXP[4] / "SDPA.md", EXP[4] / "BACKEND.md", EXP[4] / "results/sdpa/profile/stages.csv"],
                dict(
                    dispatch_only=True,
                    traces=4,
                    backend=q["backend"],
                    matched_prefixes=4,
                    formal_pid_overlap=0,
                ),
                scales=[q["scale"]],
                ds=IND,
            )
    finalize(tag, 4, "analysis", docs, dict(summary=info), scales=BOTH)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        (quality if tag.startswith("sdscore") else output)(tag)

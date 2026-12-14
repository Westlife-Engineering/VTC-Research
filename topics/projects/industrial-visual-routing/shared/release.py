"""Promote audited compact tables. Annotated examples and full traces always stay private."""

from shared.closeout import *
from shared.holdout import check_seal, verify

READ_DEV = ["TRODO", "KSDD2"]


def gallery(tag, snap, scale, private=True, failed=()):
    ds = READ_DEV if private else list(IND)
    obj = load(checked_source(tag, "manifest.json"))
    assert obj["model"] == scale and obj["split"] == ("DEV" if private else "TEST")
    info = load(checked_source(snap, "audit.json"))
    assert (
        info["images"] == obj["unique"]
        and not info["page_errors"]
        and info["references"] == obj["cases"]
    )
    assert sum(int(x["taken"]) for x in read(checked_source(tag, "denominators.csv"))) == obj["cases"]
    finalize(
        tag,
        3,
        "analysis",
        [],
        dict(
            offline=True,
            **{k: obj[k] for k in ("model", "split", "unique", "cases", "groups", "recipe")},
        ),
        ds=ds,
        scales=[scale],
    )
    for prior, reason in failed:
        finalize(prior, 3, "analysis", [], dict(accepted=False), fail=reason, ds=ds, scales=[scale])
    finalize(
        snap,
        3,
        "analysis",
        [],
        dict(offline=True, **info),
        extra_parents=[idrun(t).name for t, _ in failed],
        ds=ds,
        scales=[scale],
    )


def pre():
    s = publish("devreview", 3, "corrected_dev.csv")
    observations = len(read(checked_source("devreview", "sensitivity_rows.csv")))
    assert observations == 7712
    finalize(
        "devreview",
        3,
        "score-only",
        [s],
        dict(
            scored=observations,
            comparisons=len(read(s)),
            development_only=True,
            diagnostic_ids=len(read(checked_source("devreview", "diagnostic_ids.csv"))),
            bootstrap=2000,
            seed=42,
            annotation=digest(R / "inputs/TRODO.review.json"),
        ),
        scales=BOTH,
        ds=READ_DEV,
    )
    gallery(
        "democases",
        "demoshotsa",
        "7B",
        failed=[
            (
                "demoshots",
                "浏览器测试框架的字符串等待表达式触发离线页面策略，改由测试进程等待，保留原页面策略。",
            )
        ],
    )
    control = load(checked_source("isoanchor", "reference.json"))
    assert control["demo"] and len(control["cases"]) == 106
    finalize(
        "isoanchor",
        4,
        "analysis",
        [],
        dict(
            warm_and_unique_dev=106,
            matched_requests=3264,
            arms=sorted(control["arms"]),
            mismatches=0,
            scope="development overlaps only, two full timing rounds",
        ),
    )


def pilots():
    alloc = load(checked_source("allocationpilot", "summary.json"))
    assert alloc["checks"] == 3456 and alloc["dev"]
    sources = [
        publish("allocationpilot", 3, r + ".csv", "dev_" + r + ".csv")
        for r in ("allocation", "relevance")
    ]
    finalize("allocationpilot", 3, "analysis", sources, dict(geometry=alloc, allocation_mismatches=0))
    sources = [publish("devchart", 3, r) for r in ("swap.csv", "swap.png")]
    assert len(read(sources[0])) == 8
    finalize(
        "devchart",
        3,
        "analysis",
        sources,
        dict(development_only=True, controls="matched random substitutions", series=4),
        ds=READ_DEV,
    )


def assets():
    sources = [publish("assets", 3, f) for f in ("assets.lock.json", "splits.csv")]
    manifest_file = load(sources[0])
    rec = dict(
        archives=4,
        extracted_files=sum(manifest_file["data"][k]["archive"]["members"] for k in IND),
        model_keys={k: v["tensor_count"] for k, v in manifest_file["models"].items()},
        label_manifests=len(manifest_file["data"]),
        sealed=manifest_file["industrial_lock"]["sha256"],
        original_files="gpu41",
        remote_copy=False,
    )
    assert rec["model_keys"] == {"7B": 729, "3B": 824} and rec["extracted_files"] == 30197
    finalize("assets", 3, "analysis", sources, rec, ds=ALL, scales=BOTH)


def geometric():
    src = [publish("geometry", 3, k) for k in ("coarse.json", "coordinates.csv")]
    meta = load(src[0])
    assert sum(q["full"] for q in meta["views"]) == 21899
    finalize(
        "geometry",
        3,
        "analysis",
        src,
        dict(mapping=meta, sample_identity_hash="sha256", consumed_alternative="wrong_id"),
        ds=[*IND, "OCRBench"],
    )
    control = publish("wrongviews", 3, "controls.csv")
    rows = read(control)
    assert len(rows) == 8 and all(r["inputs"] == r["supplied_tensor_verified"] == "64" for r in rows)
    finalize(
        "wrongviews",
        3,
        "analysis",
        [control],
        dict(checked=512, verified_source_tensors=512, exact_generated_ids=512, development_only=True),
        scales=BOTH,
    )


def raw_stage(k, stage):
    scale = k + "B"
    tag = stage + k
    score = "score" + tag
    run = idrun(tag)
    seal = check_seal()
    cfg = verify_config(run)
    assert cfg["scale"] == scale and cfg["kind"] == stage
    assert verify(scale, stage, cfg["jobs"]) == cfg["files"]["inputs/industrial-lock.json"]
    ds = list(DEF) if stage == "cal" else list(IND)
    counts = load(checked_source(score, "counts.json"))
    assert (
        counts["accepted"]
        == load(run / "complete.json")["predictions"]
        == seal["matrices"][scale][stage]["total"]
    )
    issues = Counter()
    sources = []
    n = 0
    by_source = {}
    for d in ds:
        checks = load(checked_source(score, d + ".checks.json"))
        assert checks["raw"] == run.name and checks["config"] == digest(run / "config.json")
        assert checks["manifest"] == digest(manifest(d)) and checks["scored"] == digest(
            checked_source(score, d + ".jsonl.gz")
        )
        tab = checks["arms"]
        assert set(tab) == set(seal["matrices"][scale][stage]["labels"][d])
        m = len(prepared(d, stage))
        assert all(x["n"] == m for x in tab.values()) and m * len(tab) == counts["sources"][d]
        by_source[d] = dict(images=m, arms=len(tab), rows_scored=m * len(tab))
        for q in tab.values():
            issues.update(q)
        if stage == "cal":
            p = d + ".thresholds.csv"
            src = publish(score, 3, p, scale + "/" + d + "/thresholds.csv")
            rows = read(src)
            for r in rows:
                assert int(r["alarm_count"]) <= int(r["n"]) - int(r["rank"])
            n += len(rows)
            sources.append(src)
    assert issues["n"] == counts["accepted"]
    verify_tag = "audit" + tag
    result = publish(verify_tag, 3, "verified.json", scale + "/" + stage + "_verification.json")
    audit = load(result)
    assert audit["totals"][stage + "_rows"] == issues["n"]
    if stage == "cal":
        assert audit["totals"]["cutoffs"] == n
    finalize(
        tag,
        3,
        "inference",
        [result],
        dict(locked=True, shards=len(cfg["jobs"]), cohorts=by_source, summary=issues),
    )
    finalize(
        score,
        3,
        "score-only",
        sources + [result],
        dict(scored=issues["n"], normal_calibration=n, issues=dict(issues)),
        scales=[scale],
        ds=ds,
    )
    return audit, result


def cal(k):
    audit, p = raw_stage(k, "cal")
    finalize("auditcal" + k, 3, "analysis", [p], dict(recomputed=audit), ds=list(DEF), scales=[k + "B"])


def test(k):
    scale = k + "B"
    audit, p = raw_stage(k, "test")
    source = []
    results = []
    raw = "stats" + k
    for d in IND:
        for col in (
            "quality",
            "marginal",
            "paired",
            "slices",
            "transitions",
            "coverage_moves",
            "move_coverage",
            "numeric_transitions" if d == "TRODO" else "categories",
        ):
            f = d + "/" + col + ".csv"
            t = publish(raw, 3, f, scale + "/" + f)
            source.append(t)
            if col != "quality":
                continue
            for line in read(t):
                assert line["source"] == d and line["scale"] == scale
                fields = (
                    ["exact", "cer", "numeric", "leading_exact", "point_miss", "false_point"]
                    if d == "TRODO"
                    else ["auroc", "ap", "recall", "fpr", "dense_recall", "dense_fpr"]
                )
                for key in fields:
                    results.append(
                        metric(
                            d,
                            "test",
                            scale + "." + line["arm"],
                            key,
                            float(line[key]) * 100,
                            "%",
                            ref(t),
                        )
                    )
    finalize(
        raw,
        3,
        "analysis",
        source,
        dict(
            scored=audit["totals"]["test_rows"],
            library_arms=audit["totals"]["quality_rows"],
            bootstrap=2000,
            seed=42,
            groups=True,
        ),
        results,
        scales=[scale],
    )
    finalize("audittest" + k, 3, "analysis", [p], dict(recomputed=audit), scales=[scale])
    anchor = load(checked_source("anchor" + k, "reference.json"))
    assert len(anchor["cases"]) == 220 and not anchor["demo"]
    finalize(
        "anchor" + k,
        4,
        "analysis",
        [],
        dict(
            inputs=220,
            checked=220 * len(anchor["arms"]),
            arms=list(anchor["arms"]),
            reference=anchor["raw"],
        ),
        scales=[scale],
    )


if __name__ == "__main__":
    op = sys.argv[1]
    if op == "geometry":
        geometric()
    elif op == "assets":
        assets()
    elif op == "pilots":
        pilots()
    elif op == "pre":
        pre()
    elif op in ("cal", "test"):
        {"cal": cal, "test": test}[op](sys.argv[2])
    elif op == "gallery":
        k = sys.argv[2]
        gallery("cases" + k, "plates" + k, k + "B", False)
    else:
        raise ValueError(op)

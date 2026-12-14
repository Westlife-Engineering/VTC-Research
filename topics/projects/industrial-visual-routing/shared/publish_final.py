"""Register derived tables in parent order. Large traces remain in the private directory."""

from shared.closeout import *
from shared.holdout import check_seal, LOCK


def get_outputs(tag):
    return {k.removeprefix("outputs/") for k in load(idrun(tag) / "complete.json")["outputs"]}


def aggregate(tag):
    info = load(checked_source(tag, "summary.json"))
    sources = []
    if tag.startswith("allocation"):
        k = tag[-1]
        scale = k + "B"
        assert not info["dev"] and info["scale"] == scale
        assert info["checks"] == sum(sum(x.values()) for x in info["rechecked"].values()) > 0
        for f in ("relevance.csv", "allocation.csv"):
            sources.append(publish(tag, 3, f, scale + "/" + f))
        finalize(
            tag,
            3,
            "analysis",
            sources,
            dict(allocations=info, reconstruction_disagreements=0),
            scales=[scale],
        )
        return
    assert tag in ["factors", "robust", "symptoms", "operating", "saliency", "switching"]
    assert info["seed"] == 42 and info.get("reps", info.get("replicates")) == 2000
    for field, n in sorted(info["tables"].items()):
        f = field + ".csv"
        meta = checked_source(tag, f)
        a = read(meta)
        assert len(a) == n and n > 0
        assert not set(a[0]) & {
            "id",
            "raw",
            "gold",
            "image_path",
            "sha",
            "prediction",
            "sample",
            "group_id",
        }
        sources.append(publish(tag, 3, f, "diagnostics/" + f))
    if tag == "switching":
        assert info["exploratory"] and info["tables"] == {"substitution": 1038}
        assert info["reference_rows"] == len(read(checked_source("factors", "common_errors.csv")))
    if tag == "saliency":
        assert info["exploratory"] and len(info["tables"]) == 3
        sources.append(publish(tag, 3, "erc_profiles.png", "figures/erc_profiles.png"))
    finalize(
        tag,
        3,
        "analysis",
        sources,
        dict(evidence=info, scope="matched exploratory diagnostics"),
        ds=["TRODO"] if tag == "symptoms" else DEF if tag == "operating" else IND,
        scales=BOTH,
    )


def figures(tag):
    e = 4 if tag == "timefig" else 3
    files = sorted(get_outputs(tag))
    names = [f for f in files if f.endswith(".png")]
    assert len(names) == {"timefig": 10, "qualityfig": 5, "unionfig": 1}[tag]
    sources = [publish(tag, e, f, "figures/" + f) for f in files]
    for p in sources:
        if p.suffix == ".png":
            assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    finalize(tag, e, "analysis", sources, dict(figures=names, derived_only=True), scales=BOTH)


def interrupted_retest(cfg):
    """Register a hard stop as a failed parent, never a selection candidate."""
    if cfg["tag"] != "time7r1b":
        return []
    tag = "time7r1"
    bad = idrun(tag)
    prior = load(bad / "config.json")
    note = load(bad / "attempt-01/launcher.json")
    assert not (bad / "complete.json").exists() and not list((bad / "outputs").glob("*.done"))
    assert note["replacement"] == cfg["run_id"] and note["exit_code"] == 143
    for k in (
        "jobs",
        "scale",
        "model",
        "arms",
        "files",
        "parents",
        "code",
        "parent_receipts",
        "retry_policy",
        "eligibility",
    ):
        assert cfg[k] == prior[k], k
    finalize(
        tag,
        4,
        "evaluation",
        [EXP[4] / "MEASUREMENT.md"],
        dict(
            capture_complete=False,
            suite="main",
            replacement=cfg["run_id"],
            accepted_pairs=0,
            launcher_exit=143,
            child_exit_status="unavailable",
            worker_duration="telemetry upper bound",
        ),
        fail="复测启动命令返回 143，两个子进程消失，未完成任何配对。保留部分文件和未关闭回执。原 11 对全部用新运行重测。",
        scales=["7B"],
        ds=IND,
    )
    return [bad.name]


def timed(tag):
    summary = load(checked_source(tag, "summary.json"))
    scale = summary["scale"]
    suite = summary["suite"]
    sdpa = tag.startswith("sd")
    assert suite in ("main", "segments") and (suite == "main") == tag.removeprefix("sd").startswith(
        "bench"
    )
    prefix = ("sdpa/" if sdpa else "") + scale + "/" + suite + "/"
    assert not summary["pending"] and summary["selected"] == (14 if scale == "7B" else 4) * 2 * (
        4 if suite == "main" else 1
    )
    sources = []
    published = {}
    for f in sorted(get_outputs(tag)):
        assert f.endswith(".csv") or f == "summary.json"
        published[f] = p = publish(tag, 4, f, prefix + f)
        sources.append(p)
    d = read(published["decisions.csv"])
    statuses = Counter(x["status"] for x in d)
    assert len(d) == summary["attempts"] and sum(int(x["included"]) for x in d) == summary["selected"]
    assert sum(int(x["n"]) for x in d) == summary["all"]
    assert sum(int(x["n"]) for x in d if x["included"] == "1") == summary["accepted"]
    assert sum(int(x["n"]) - int(x["warm"]) for x in d if x["included"] == "1") == summary["timed"]
    assert all(x["status"] == "clean" for x in d if x["included"] == "1")
    parents = load(idrun(tag) / "config.json")["parents"][1:]
    assert set(parents) == set(summary["receipts"]) == {x["run"] for x in d}
    for name in parents:
        run = R / name
        cfg = verify_config(run)
        assert cfg["backend"] == ("sdpa" if sdpa else "eager")
        rtag = cfg["tag"]
        assert summary["receipts"][name] == digest(run / "complete.json")
        items = [x for x in d if x["run"] == name]
        assert all(x["tag"] == rtag for x in items)
        assert sum(int(x["n"]) for x in items) == load(run / "complete.json")["predictions"]
        # A complete capture is distinct from admissibility for a timing statistic.
        finalize(
            rtag,
            4,
            "evaluation",
            [published["decisions.csv"]],
            dict(
                capture_complete=True,
                suite=suite,
                decision_unit="task, candidate, fixed length, both arms and all phases including warm-up",
                eligible=sum(int(x["included"]) for x in items),
                by_status=dict(Counter(r["status"] for r in items)),
                decision_table=ref(published["decisions.csv"]),
                mask=232,
            ),
            extra_parents=interrupted_retest(cfg),
            scales=[scale],
            ds=IND,
        )
    metrics = []
    if suite == "main":
        natural = published["natural.csv"]
        for r in read(natural):
            if r["scope"] != "pooled":
                continue
            for key in ["ttft", "e2e", "peak"] + ([] if r["task"] == "reading" else ["decision"]):
                for stat in ["candidate", "dense", "ratio"]:
                    unit = "ratio" if stat == "ratio" else "bytes" if key == "peak" else "ms"
                    statname = ("peak_allocated" if key == "peak" else "median_" + key) + "_" + stat
                    metrics.append(
                        metric(
                            "TRODO" if r["task"] == "reading" else "balanced_defects",
                            "test-100",
                            scale + (".sdpa." if sdpa else ".") + r["arm"],
                            statname,
                            r[key + "_" + stat],
                            unit,
                            ref(natural),
                        )
                    )
    finalize(
        tag,
        4,
        "analysis",
        sources,
        dict(disposition=dict(statuses), parity=summary),
        metrics=metrics,
        scales=[scale],
    )


def derived(tag):
    if tag == "fronts":
        names = ["points.csv", "fronts.csv", "equal_time.csv", "decomposition.csv", "audit.json"]
        q = load(checked_source(tag, "audit.json"))
        assert q["rows"] == 140 and q["fronts"] == 68 and q["decompositions"] == 180
        assert q["matched"] == 7 * len(load(LOCK)["protocol"]["iso"]["selection"])
        info = dict(reproduced=q)
    elif tag == "timeaudit":
        names = ["verification.json"]
        q = load(checked_source(tag, names[0]))
        assert q["mismatches"] == 0 and q["rebuilt"]["timed"] == 64800
        info = dict(verification=q)
    elif tag == "sensitivity2":
        names = ["length_effects.csv", "order_sensitivity.csv", "single_device.csv", "sensitivity.json"]
        q = load(checked_source(tag, names[-1]))
        assert q["audit"] == digest(idrun("timeaudit") / "complete.json")
        assert q["single_device_snapshot"] == digest(R / "inputs/single-device.json")
        assert len(read(checked_source(tag, names[2]))) == 8
        assert q["checked_pairs"] == 7200 and q["checked_fronts"] == 68 and q["alarm_fronts"] == 12
        assert (
            len(read(checked_source(tag, names[0]))) == 90
            and len(read(checked_source(tag, names[1]))) == 80
        )
        info = dict(diagnostics=q)
    elif tag == "dashboard":
        names = ["compare.html", "dashboard.json"]
        q = load(checked_source(tag, names[1]))
        assert (
            q["sha"] == digest(checked_source(tag, names[0]))
            and q["arms"] == 165
            and q["chart_views"] == 54
        )
        assert q["external"] == 0 and not q["errors"]
        info = dict(browser=q)
    else:
        raise KeyError(tag)
    sources = [publish(tag, 4, f) for f in names]
    retry = failed_export(tag)
    finalize(tag, 4, "analysis", sources, info, scales=BOTH, extra_parents=retry)


def failed_export(tag):
    failures = {
        "sensitivity2": (
            "TypeError",
            "导出单卡验证表时重复传入 cores，未产出结果。已修正字典构造并核对原采集器哈希。",
        ),
        "verifytime2": (
            "FileNotFoundError",
            "前序表导出失败，无法读取其完整回执。成功导出后全量重跑。",
        ),
    }
    failures["verifytime3"] = (
        "FileNotFoundError",
        "隔离复算目录中缺少 config.json。重放时带入与原回执散列完全一致的只读来源配置。",
    )
    if tag not in failures:
        return []
    needle, why = failures[tag]
    prev = "verifytime2" if tag == "verifytime3" else tag[:-1]
    run = idrun(prev)
    assert not (run / "complete.json").exists() and needle in (run / "attempt-01/cpu.log").read_text()
    finalize(
        prev,
        4,
        "analysis",
        [EXP[4] / "MEASUREMENT.md"],
        dict(replacement=idrun(tag).name, accepted=False),
        fail=why,
        extra_parents=failed_export(prev),
        scales=BOTH,
    )
    return [run.name]


def recheck(tag):
    e = {
        "verifyr1": 1,
        "verifyr2": 2,
        "verifyocrbackend": 2,
        "verify7": 3,
        "verify3": 3,
        "verifytime3": 4,
        "verifybackend3": 4,
        "verifybackend7": 4,
        "verifyhardware": 4,
        "verifyassets": 3,
        "verifyquality": 3,
        "verifyswitch": 3,
    }[tag]
    src = publish(
        tag,
        e,
        "recheck.json",
        "verifytime.json" if tag == "verifytime3" else tag + ".json",
    )
    report = load(src)
    assert report["passed"] == len(report["compared"]) and report["differences"] == 0
    for run in report["compared"]:
        assert run["completion"] == digest(R / run["run"] / "complete.json")
    sets = {1: ["POPE", "TextVQA", "MMBench"], 2: ["OCRBench"], 3: IND, 4: IND}
    finalize(
        tag,
        e,
        "analysis",
        [src],
        dict(compared=report["passed"], outputs=report["outputs"], differences=0),
        scales=(
            ["7B"]
            if e < 3
            else [tag[-1] + "B"]
            if tag in ("verify7", "verify3", "verifybackend3", "verifybackend7")
            else BOTH
        ),
        ds=ALL if tag == "verifyassets" else sets[e],
        extra_parents=failed_export(tag),
    )


if __name__ == "__main__":
    check_seal()
    assert len(sys.argv) > 1
    for tag in sys.argv[1:]:
        if tag.startswith("verify"):
            recheck(tag)
        elif tag.startswith(
            ("allocation", "symptoms", "robust", "factors", "operating", "saliency", "switching")
        ):
            aggregate(tag)
        elif tag in ("qualityfig", "timefig", "unionfig"):
            figures(tag)
        elif tag.startswith(("split", "bench", "sdsplit", "sdbench")):
            timed(tag)
        else:
            derived(tag)

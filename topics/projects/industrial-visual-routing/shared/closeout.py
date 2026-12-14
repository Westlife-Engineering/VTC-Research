"""Publish compact tables straight from the immutable source records; no Git actions."""

from __future__ import annotations
from shared.registry import *
from pathlib import Path
import csv, math, shutil, sys

EXP = {i: Path(os.environ["E" + str(i)]) for i in range(1, 5)}
PUB = ["POPE", "TextVQA"]
PILOT = list(IND) + PUB
ALL = list(IND) + list(PUBLIC)
BOTH = ["7B", "3B"]


def checked_source(tag, name):
    path = idrun(tag)
    cfg = load(path / "config.json")
    receipt = load(path / "complete.json")
    assert cfg["tag"] == tag and digest(path / "config.json") == receipt["config"]
    for f, h in cfg["code"].items():
        assert digest(path / "snapshot" / f) == h
    assert cfg["kind"] == "cpu"
    p = path / "outputs" / name
    stat = receipt["outputs"]["outputs/" + name]
    assert p.stat().st_size == stat["bytes"] and digest(p) == stat["sha"]
    return p


def publish(tag, e, name, dest=None):
    p = checked_source(tag, name)
    out = EXP[e] / "results" / (dest or name)
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        assert digest(p) == digest(out), out
    else:
        shutil.copyfile(p, out)
    return out


def probe(tag, e):
    traces = parity(idrun(tag))
    txt = dict(
        native_max_abs_logit_error=0,
        teacher_forced_positions=8,
        teacher_max_abs_error=0,
        kv_layers=min(t["equal_kv_layers"] for t in traces),
        greedy_prefix_and_stop="exact",
        peak_bytes=max(t["max_allocated"] for t in traces),
        shapes=len(traces),
    )
    finalize(tag, e, "evaluation", [], txt)


def ocr(variant):
    tag = "ocr" + variant
    if variant:
        probe("check" + variant, 2)
    src = ["OCRBench"]
    summary = publish("score" + tag, 2, tag + "_scores.csv")
    rows = read(summary)
    assert len(rows) == 5 and all(int(r["n"]) == 1000 for r in rows)
    primary = not variant
    finalize(
        tag,
        2,
        "inference",
        [summary],
        dict(
            primary=primary,
            variant=variant or "base",
            cap=sum(int(r["cap"]) for r in rows),
            empty=sum(int(r["empty"]) for r in rows),
            dpp_degenerate_steps=sum(int(r["degenerate_steps"]) for r in rows),
            pressure=False,
        ),
    )
    sources = [summary] + [
        publish("score" + tag, 2, tag + "_" + sub + ".csv")
        for sub in ("category", "paired", "transitions")
    ]
    met = [
        metric(
            "OCRBench",
            "v1/test",
            tag + "." + r["arm"],
            "total",
            r["points"],
            "points/1000",
            ref(summary),
        )
        for r in rows
    ]
    finalize(
        "score" + tag,
        2,
        "score-only",
        sources,
        dict(
            scored=5000,
            primary=primary,
            bootstrap=2000,
            seed=42,
            exact_paper_match=False,
            scorer="a863517758764b2da7be0b5649d68fa744ab73e6",
        ),
        met,
        ds=src,
    )


def prelim():
    probe("parity7", 1)
    finalize(
        "r2pilot", 2, "inference", [], dict(scope="TextVQA dev 64 groups, 108 questions. 1008 x 1008.")
    )
    sources = [publish("scorepilot", 2, "pilot_" + x + ".csv") for x in ("scores", "paired")]
    finalize(
        "scorepilot",
        2,
        "score-only",
        sources,
        dict(scored=972, positions="compact sensitivity only", primary_sign="positive"),
        ds=sorted(set(j["source"] for j in verify_config(idrun("parity7"))["jobs"])),
    )
    ocr("")
    probe("sizes", 3)
    probe("parity3", 3)
    finalize("dev3", 3, "inference", [], dict(images=256))
    finalize(
        "dev7",
        3,
        "inference",
        [],
        dict(accepted=False, matched_partial_keys_after_retry=2400),
        fail="按几何分组的计算顺序与逐臂序列不符。首批序列验收中断，禁止纳入正式结果。",
    )
    finalize(
        "dev7a",
        3,
        "inference",
        [],
        dict(accepted=False),
        fail="多批次同时导入，显存读数尚未反映先启动的本项目进程，加载 OOM。后续持有每 UUID 的跨进程锁。",
    )
    finalize(
        "dev7b",
        3,
        "inference",
        [],
        dict(industrial_images=256, public_questions=300, release_matches=792, rechecked_retry=2400),
    )
    for k in ("3", "7"):
        finalize(
            "dev" + k + "score",
            3,
            "score-only",
            [],
            dict(
                superseded=True,
                exception="保留任务分数。不同几何或错图的覆盖率不适用，重算见 devfinal。",
            ),
            scales=[k + "B"],
            ds=PILOT if k == "7" else list(IND),
        )
    probe("hi3check", 3)
    finalize("hi3", 3, "inference", [], dict(images=64, development_only=True))
    tab = [
        publish("devfinal", 3, fn + ".csv")
        for fn in (
            "checks",
            "dev_summary",
            "dev_pairs",
            "dev_general",
            "general_pairs",
            "general_transitions",
        )
    ]
    entries = read(tab[0])
    n = sum(int(r["n"] or "0") for r in entries)
    assert n == 17212 + 3072 + 256
    finalize(
        "devfinal",
        3,
        "score-only",
        tab,
        dict(
            scored=n,
            bootstrap=2000,
            seed=42,
            development_only=True,
            compared_interrupted_rows=2400,
            compared_release_rows=792,
            geometry_coverage="excluded",
        ),
        extra_parents=[idrun("dev7score").name, idrun("dev3score").name],
        scales=BOTH,
        ds=ALL,
    )
    finalize("prefix", 1, "evaluation", [], dict(layer=0, common_length=672, zero_future="unchanged"))
    p = checked_source("prefixscore", "prefix_pairs.csv")
    q = read(p)
    assert len(q) == 524 and all(x["equal_after_padding"] == "True" for x in q)
    finalize(
        "prefixscore", 1, "analysis", [], dict(pairs=len(q), pope_pairs=480, padding_changes=0), ds=PUB
    )
    finalize("pressure", 1, "inference", [], dict(group_count=500, matched_release_C64=3000))
    s = [
        publish("pressurescore", 1, fn + ".csv", target + ".csv")
        for fn, target in [
            ("pressure", "pressure"),
            ("paired", "pressure_paired"),
            ("transitions", "pressure_transitions"),
        ]
    ]
    assert digest(checked_source("pressurescore", "prefix_pairs.csv")) == digest(p)
    met = [
        metric("POPE", "adversarial", r["arm"], col, 100 * float(r[col]), "%", ref(s[0]))
        for r in read(s[0])
        for col in ["f1", "tpr", "fpr"]
        if r["arm"] not in ["D", "C", "C64"]
    ]
    finalize(
        "pressurescore",
        1,
        "score-only",
        s,
        dict(
            scored=12000,
            matched_release_C64=3000,
            rechecked_prefix_pairs=len(q),
            bootstrap=2000,
            seed=42,
        ),
        met,
        ds=PUB,
    )
    for variant in ("stack", "vqa"):
        ocr(variant)


def peer():
    ocr("kit")
    path = publish("compareocr", 2, "paired_changes.csv")
    assert len(read(path)) == 20
    finalize(
        "compareocr",
        2,
        "analysis",
        [path],
        dict(rows_joined=20000, comparisons=20),
        extra_parents=[idrun("score" + t).name for t in ("ocr", "ocrstack", "ocrvqa", "ocrkit")],
        ds=["OCRBench"],
    )


def iso_dev():
    s = [
        publish("isochoose", 4, f)
        for f in ("iso_summary.csv", "selection.csv", "isoblocks.csv", "decision.json")
    ]
    obj = load(s[-1])
    blocks = read(s[2])
    assert sum(int(x["accepted"]) for x in blocks) == 8
    for run, score in (("iso7", "isoscore"), ("iso7b", "isoscoreb")):
        tab = [x for x in blocks if x["run"] == idrun(run).name]
        bad = [x["job"] for x in tab if int(x["flagged"])]
        assert len(tab) == 8
        finalize(
            run,
            4,
            "evaluation",
            [s[2]],
            dict(
                acquisition="complete",
                dev=96,
                warm_per_arm_per_block=10,
                blocks=8,
                rejected=bad,
                used_in_decision=sum(int(x["accepted"]) for x in tab),
                reverse=True,
                paired=True,
            ),
        )
        finalize(
            score,
            4,
            "analysis",
            [s[2]],
            dict(accepted=False, invalid_blocks=bad),
            fail="单轮未得到完整八个无瞬时降频标记的区组，整组隔离后按时序取完整复测。",
        )
    met = [
        metric("TTFT-dev", r["task"], r["arm"], "median", r["median"], "ms", ref(s[0]))
        for r in read(s[0])
        if r["block"] == "all"
    ]
    finalize(
        "isochoose",
        4,
        "analysis",
        s,
        dict(
            development_only=True,
            requests=1920,
            unique_inputs=96,
            unique_devices=len({x["uuid"] for x in blocks if x["accepted"] == "1"}),
            decision=obj,
        ),
        met,
    )


if __name__ == "__main__":
    {"prelim": prelim, "peer": peer, "iso": iso_dev}[sys.argv[1]]()

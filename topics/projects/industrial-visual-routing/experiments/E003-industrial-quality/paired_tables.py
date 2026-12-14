"""Render the paired evidence from released tables without reading private image files."""

import sys, csv, math
from pathlib import Path
from shared.specs import MAIN, M2, M3, M4, PRESSURE, EXTEND, spec

HERE = Path(__file__).resolve().parent
REPORT = HERE / "PAIRED.md"
CONTROLS = [("C", "B"), ("C", "L"), ("Q", "N"), ("UD", "UP"), ("LD", "LP")]


def table(names):
    return ["|" + "|".join(names) + "|", "|---|" + "---:|" * (len(names) - 1)]


def pct(n):
    return f"{100 * float(n):.2f}".replace("-", "−")


def bounds(r, main=True):
    assert int(r["valid_reps"]) in range(1, 2001)
    tail = "" if r["valid_reps"] == "2000" else f" ({r['valid_reps']})"
    return (pct(r["value"]) + " " if main else "") + f"[{pct(r['low'])}, {pct(r['high'])}]" + tail


def per(scale, d):
    prefix = f"results/{scale}/{d}"

    def index(name, *fields):
        with (HERE / prefix / (name + ".csv")).open(encoding="utf-8") as f:
            items = list(csv.DictReader(f))
        assert all(r["scale"] == scale and r["source"] == d for r in items)
        results = {(tuple(r[k] for k in fields) if len(fields) > 1 else r[fields[0]]): r for r in items}
        assert len(results) == len(items)
        return results

    q = index("quality", "arm")
    p = index("paired", "arm", "reference", "metric")
    tr = index("transitions", "arm", "reference", "slice")
    margin = index("marginal", "arm", "metric")
    ocr = d == "TRODO"
    metric = "exact" if ocr else "auroc"
    y = q["D"]
    if ocr:
        note = f"完整串 {y['verified']} 张、{int(y['chars']):,} 字符，数值 {y['n']} 张。D 整串正确 {y['correct']} 张，错误 {int(y['verified']) - int(y['correct'])} 张。"
        cols = ["整串正确", "整串 %", "相对 D，pp", "救回 / 丢失", "CER %", "数值 %", "有效输出 %"]
    else:
        note = f"{y['categories']} 类，{y['pos']} 张异常、{y['neg']} 张正常。D 检出 {y['tp']} 张、误报 {y['fp']} 张。"
        cols = [
            "AUROC %",
            "相对 D，pp",
            "AP %",
            "召回 %",
            "误报 %",
            "TP / FP",
            "异常 + / −",
            "正常 + / −",
        ]
    names = ["方法", "视觉行"] + cols
    page = [
        f"### {scale} · {d}",
        "",
        note
        + "完整数据见"
        + "、".join(
            f"[{title}]({prefix}/{name}.csv)"
            for title, name in [
                ("主表", "quality"),
                ("单臂区间", "marginal"),
                ("配对差", "paired"),
                ("两向转移", "transitions"),
                ("切片", "slices"),
                ("数值转移", "numeric_transitions") if ocr else ("分类工作点", "categories"),
            ]
        )
        + "。",
        "",
    ] + table(names)

    def move(a, b, s):
        if a == b:
            return "—"
        r = tr[a, b, s]
        total = sum(int(r[k]) for k in ("loss", "gain", "both_right", "both_wrong"))
        count = (
            lambda x: int(q[x]["correct"])
            if ocr
            else int(q[x]["tp"])
            if s == "positive"
            else int(q[x]["tn"])
        )
        assert (
            total == int(r["n"]) == int(y["verified" if ocr else "pos" if s == "positive" else "neg"])
        )
        assert count(a) == int(r["gain"]) + int(r["both_right"])
        assert count(b) == int(r["loss"]) + int(r["both_right"])
        return f"{r['gain']} / {r['loss']}"

    def delta(a, b, m):
        r = p[a, b, m]
        assert math.isclose(float(q[a][m]) - float(q[b][m]), float(r["value"]), abs_tol=2e-10)
        return bounds(r)

    def add_row(cells):
        page.append("|" + "|".join(cells) + "|")

    labels = MAIN.copy()
    if scale == "7B":
        labels += ["Z616"] + M2 + M3 + M4
        if d in ("KSDD2", "TRODO"):
            labels += PRESSURE
        if ocr:
            labels += EXTEND
    assert set(labels) == set(q) and len(labels) == len(q)
    for a in labels:
        r = q[a]
        c = spec(a)
        assert int(r["k"]) == c.k and int(r["n_input"]) == c.n
        n = f"{c.k}" if c.depth == 0 else f"{c.n}×{c.depth}→{c.k}"
        gap = delta(a, "D", metric) if a != "D" else "自身 " + bounds(margin[a, metric], False)
        if ocr:
            extra = [
                r["correct"],
                pct(r[metric]),
                gap,
                move(a, "D", "verified"),
                pct(r["cer"]),
                pct(r["numeric"]),
                pct(int(r["valid"]) / int(r["n"])),
            ]
        else:
            extra = [
                pct(r[metric]),
                gap,
                pct(r["ap"]),
                pct(r["recall"]),
                pct(r["fpr"]),
                f"{r['tp']} / {r['fp']}",
                move(a, "D", "positive"),
                move(a, "D", "normal"),
            ]
        assert len(extra) == len(cols)
        add_row([a, n] + extra)
    page += ["", "**固定因素的预设对照**", ""]
    page += table(
        ["左减右", "整串 Δ", "CER Δ", "数值 Δ", "救回 / 丢失"]
        if ocr
        else ["左减右", "AUROC Δ", "召回 Δ", "误报 Δ", "异常 + / −", "正常 + / −"]
    )
    for a, b in CONTROLS:
        if a not in labels:
            continue
        assert p[a, b, metric]["primary"] == "1"
        names = [metric, "cer", "numeric"] if ocr else [metric, "recall", "fpr"]
        add_row(
            [a + "−" + b]
            + [delta(a, b, m) for m in names]
            + [move(a, b, s) for s in (["verified"] if ocr else ["positive", "normal"])]
        )
    return page + [""]


def render():
    text = [
        "# 四库留出配对表",
        "",
        "各页按本模型同图 D 比较。指标以 % 表示，差值以百分点显示，区间为按图像簇分层、同图配对 2,000 次重采样的 95% 分位区间。若有效次数不足，括号内给出次数。D 行只列自身主指标区间。候选行的区间均针对与 D 的差。每张表下方另列预设的单因素对照，这些区间未校正多重比较。0.00 可能源于舍入，含零判断以各库原表为准。例如 3B KSDD2 的 C−B AUROC 差，单对区间下界为 +0.0034 pp。细节见[统计口径](ANALYSIS.md)和[开发验证](DEVELOPMENT.md)。",
        "",
        "视觉行按每张图经过 merger 后的 token 数计算。直接写数字表示从语言模型入口起的视觉行数。576×1→192 表示首层保留 576 行，后续层各 192 行。FastV 有两层全看。语言层数为 7B 的 28 层、3B 的 36 层。D 与 Z 系列使用对应大小的完整网格。",
        "",
        "救回和丢失均以右侧参考为起点。异常 + / − 是从漏检转检出和从检出转漏检。正常 + / − 是消除误报和新增误报。次数按图计，各类别的 AUROC、AP、召回和误报率另做等权平均，因此次数差与平均率差的方向可能不同。读数的有效输出率以全部数值样本为分母，CER 只计可核整串。",
        "",
    ]
    for d in ("TRODO", "MVTec", "VisA", "KSDD2"):
        text += ["## " + d, ""]
        for s in ("7B", "3B"):
            text += per(s, d)
    return "\n".join(text)


if __name__ == "__main__":
    body = render()
    if sys.argv[1:] == ["--write"]:
        REPORT.write_text(body, encoding="utf-8")
    else:
        assert REPORT.read_text(encoding="utf-8") == body
    print("checked", REPORT.name, len(body.splitlines()))

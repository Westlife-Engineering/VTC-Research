"""Render ``results/REPORT.md`` from the tables in ``results/`` and the records in ``runs/``, then
check every number of the report against them (E007's checker).

    python -m e008.report [--verify]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from .collect import ARMS8, EXP, RESULTS, ROUTE_NAMES  # noqa: F401  (also puts E007 on the path)
from .common import DATASETS, load, log  # noqa: F401

from e007.replay import CENTER
from e007.report import lowhigh, signed, thousands, verify

RUNS = EXP / "runs"
NAME = {"VisA": "VisA", "MVTec": "MVTec AD"}
LEAD = "P61_160510"
OTHERS = [name for name in ROUTE_NAMES if name != LEAD]
OWN = ["AP192", "ST", "AN"]
PARTS = ["X_RO_2_LR", "X_RO_2_FO", "X_OO_8_FR", "X_OO_8_FO", "A5_side_3", "A5_side_5"]
PAPER = ["SETS", "RAND", "UNIFORM", "NORM", "DIV", "FASTV"]
SHOWN = ["D", *ROUTE_NAMES, *OWN, *PARTS, *PAPER]
COMPARATORS = [LEAD, *OWN, *PAPER]
SELECT_ONLY = ["RAND", "UNIFORM", "NORM", "DIV"]  # read the same readout as the core selections
WAVE = {"core": "主通道", "baselines": "论文基线", "sixteen": "追加 1/16", "six": "追加 1/6", "extra": "追加 1/6 的论文基线"}
# The reading of the tables of this run, written by hand once they were final. Every number in it is one of the
# generated statements in the same section or stands in a table of this report (E007's checker).
INTERPRETATION = {
    "VisA": [
        "- **读法（工作区推断）。** 在 VisA 上，当前算法从 1/2 到 1/12 都成立：首选路由压到每图 156–162 行，微小检出、误报、"
        "宏 AUROC 和宏 AP 都没有变差（对 D 的误报差各档区间都含 0）。压缩比越大，它相对论文基线的优势越大；"
        "相对自家最好的固定动作 AP192，优势在 1/4 之后不再显著。",
        "- 从 1/2 到 1/12（每图保留 936–972 行到 156–162 行），首选路由的微小检出各档在 350–369 张之间，没有随压缩比下降；"
        "对全量输入 D（309 张）每一档都多（+41 到 +60），区间都不含 0。宏 AUROC 从 84.63（1/2）到 87.16（1/12），高于 D 的 81.04，"
        "差 +3.59 到 +6.12 个百分点，区间都不含 0；对它自己在 1/3 处的读数，1/2 一档更低、1/8 和 1/12 两档更高（区间不含 0）。"
        "误报各档 40–51 张，D 是 41 张；对 D 的差 −1 到 +10，区间都含 0。",
        "- 对论文基线：每一档上，7 条路由的微小检出都高于每一个论文基线，区间不含 0（都是 7 / 7）。首选路由比读数最高的论文基线多 "
        "+40 到 +86 张。差距随压缩比拉大，是因为论文基线随保留行数减少掉得快：Random 从 258 张（1/2）掉到 137 张（1/12），"
        "Token norm 从 286 掉到 215，FastV 从 291 掉到 256，SETS 从 314 掉到 283，而首选路由是 354 和 369。"
        "宏 AUROC 上，首选路由比读数最高的论文基线高 +3.47 到 +10.16 个百分点，每一档区间都不含 0。",
        "- 对自家固定动作：首选路由对 ST、AN 每一档都高（7 / 7）。对读数最高的自家固定动作（1/2 是 AN，1/3 起是 AP192）的优势"
        "随压缩比缩小：1/2、1/3、1/4 三档 +36、+27、+32（区间不含 0），1/5、1/8、1/12 三档 +15、+15、+8（区间含 0）。"
        "AP192 是随压缩比涨得最多的固定动作（308 张到 361 张）；自家固定动作里宏 AUROC 读数最高的（各档是 ST、AN 或 AP192）"
        "仍比首选路由低 2.51–3.70 个百分点，区间都不含 0。",
        "- 7 条路由之间分不出高下：每一档上其余 6 条对首选路由的微小检出差，都没有区间不含 0 的。",
        "- CP31 的两种读法不是处处相同。首选路由的微小检出上分不出：把 CP31 按图取（E007 的搬法）时是 358、367、363、363、382 张，"
        "对按行取的差是 +4、+3、+12、+7、+13，区间都含 0。但 1/4 一档 7 条路由按图取的宏 AUROC 都更高（+0.26 到 +0.55 个百分点，"
        "区间不含 0），1/5 一档 P61_36231、P61_36096 的微小检出按图取多 +13（区间不含 0）；没有反向的格子（第 6 节）。"
        "按行取是按压缩比换算的结果，这里两种读法并列报告，不据此挑选。",
        "- 路由的分支随压缩比变了：集中度 CP31 达到门限的校准图占比从 1/2 的 99.3% 降到 1/12 的 0.1%，“集中”那一支在 1/8 以后"
        "基本不走；1/12 处首选路由把 40.1% 的图送到 X_RO_2_LR、7.4% 送到 X_RO_2_FO、48.7% 送到 A5_side_3。门限没有重调，"
        "这是按比例换算的结果（第 11 节）；读数没有因此变差。",
        "- 专用检测器只作参照（第 8 节，输入是 672²，条件不同）：AnomalyDINO672 在 VisA 上微小检出 359 张、宏 AUROC 91.66，"
        "首选路由各档是 350–369 张和 84.63–87.16。",
        "- 计时（第 9 节）：单次语言读出从 1/2 的 0.250 秒降到 1/12 的 0.068 秒，全量输入是 0.501 秒；视觉塔每张图 1.30 秒，"
        "不随压缩比变。",
    ],
    "MVTec": [
        "- **读法（工作区推断）。** 在 MVTec AD 上，按微小检出，轻度压缩（1/2–1/4）时各方案都在同一水平，选格方案的差别显不出来："
        "测试集里微小图只有 123 张，差一张两张不算差别。按宏 AUROC，首选路由在 1/2–1/8 都高于 D（区间不含 0），每一档都高于读数最高的论文基线（区间不含 0）。"
        "压缩比加大后论文基线的微小检出掉下来（Token norm 从 1/2 的 78 张到 1/3 的 67 张、1/12 的 53 张，FastV 从 71 到 57，"
        "SETS 从 74 到 66），路由不掉，1/8、1/12 才显出优势。所以“当前算法在不同压缩比下有效”在这个库上的意思是："
        "微小检出不随压缩比变差，压缩越狠越比论文基线稳；代价是误报略多，1/4 一档比 D 多 +14 张、区间不含 0；"
        "到 1/12（每图 52–114 行）它对 D 的 AUROC 优势不再显著。",
        "- 从 1/2 到 1/12（每图保留 313–685 行到 52–114 行），首选路由的微小检出各档在 72–82 张之间，和 D 的 73 张相当："
        "差 −1 到 +9，只有 1/8 一档区间不含 0。宏 AUROC 90.81–91.51，比 D 的 89.75 高 +1.06 到 +1.76 个百分点，"
        "1/12 一档区间含 0，其余不含 0。误报 19–32 张，D 是 18 张：差 +1 到 +14，只有 1/4 一档区间不含 0。",
        "- 对论文基线，按微小检出：1/2、1/3、1/4、1/5 四档首选路由和读数最高的论文基线分不出高下（−6、+4、+5、+8，区间都含 0）；"
        "1/8、1/12 两档高 +14、+13，区间不含 0。7 条路由整体：1/2 只有对 Random 是 7 / 7；1/3 对 DivPrune、FastV 是 0 / 7，"
        "对 Token norm 是 1 / 7；1/4 对 SETS、DivPrune、FastV 是 0 / 7；1/5 一档除 SETS（0 / 7）外都是 7 / 7；"
        "1/8、1/12 两档对全部论文基线都是 7 / 7。"
        "宏 AUROC 上首选路由每一档都比读数最高的论文基线高（+2.27 到 +5.71 个百分点，区间都不含 0）。",
        "- 对自家固定动作：首选路由比读数最高的自家固定动作在 1/4、1/5、1/8 三档多 +12、+13、+10（区间不含 0），"
        "在 1/2、1/3、1/12 三档是 +2、+6、+5（区间含 0）。对 AP192 在 1/3–1/12 都是 7 / 7（1/2 是 0 / 7）；"
        "对 ST 在 1/4、1/5、1/8 是 7 / 7，在 1/3 是 3 / 7，在 1/2 和 1/12 是 0 / 7。",
        "- 7 条路由之间分不出高下：每一档上其余 6 条对首选路由的微小检出差，都没有区间不含 0 的。",
        "- CP31 的两种读法：首选路由的微小检出按图取是 74、80、80、85、81 张，对按行取的差是 +2、+1、−2、+4、+2，区间都含 0；"
        "宏 AUROC 上 1/12 一档 P61 一组的 4 条路由按图取都更低（−0.56 到 −0.57 个百分点，区间不含 0），"
        "和 VisA 上 1/4 一档的方向相反（第 6 节）。",
        "- 路由的分支随压缩比变了：集中度达到门限的校准图占比从 1/2 的 91.9% 降到 1/12 的 2.2%；1/12 处首选路由把 23.8% 的图"
        "送到 X_RO_2_LR、4.7% 送到 X_RO_2_FO、61.0% 送到 A5_side_3。门限没有重调，这是按比例换算的结果（第 11 节）。",
        "- 专用检测器只作参照（第 8 节，输入是 672²，条件不同）：AnomalyDINO672 在 MVTec AD 上微小检出 79 张、宏 AUROC 98.42，"
        "首选路由各档是 72–82 张和 90.81–91.51。",
        "- 计时（第 9 节）：单次语言读出从 1/2 的 0.180 秒降到 1/12 的 0.054 秒，全量输入是 0.304 秒；视觉塔每张图 0.87 秒。",
    ],
}

METRICS = ("micro", "fp", "auroc", "ap")  # compared across every route (route_counts.csv)
SHOWN_METRICS = ("micro", "fp", "tp", "auroc", "ap")  # printed per fraction in section 3
LABEL = dict(micro="微小检出", fp="误报", tp="全部阳性检出", auroc="宏 AUROC", ap="宏 AP")
NOTE = dict(
    D="全量输入", P61_160510="路由（E006 的首选）", P61_160690="路由", P61_36231="路由", P61_36096="路由",
    P58_95916="路由", P58_15776="路由", P53_72463="路由", AP192="自家固定动作（AnoPrune 打分的移植）", ST="自家固定动作",
    AN="自家固定动作", X_RO_2_LR="自家固定动作（路由的组成部分）", X_RO_2_FO="自家固定动作（路由的组成部分）",
    X_OO_8_FR="自家固定动作（路由的组成部分）", X_OO_8_FO="自家固定动作（路由的组成部分）",
    A5_side_3="自家固定动作（路由的组成部分）", A5_side_5="自家固定动作（路由的组成部分）",
    SETS="论文基线（AnoPrune 附录 A.2）", RAND="论文基线（AnoPrune 表 3）",
    UNIFORM="论文基线（AnoPrune 表 3）", NORM="论文基线（AnoPrune 表 3）", DIV="论文基线（DivPrune）", FASTV="论文基线（FastV）")
BRANCHES = (("share_L_LR", "低风险→X_RO_2_LR"), ("share_L_FO", "低风险→X_RO_2_FO"), ("share_U_FR", "集中→X_OO_8_FR"),
            ("share_U_FO", "集中→X_OO_8_FO"), ("share_B_A5_3", "背景→A5_side_3"))


def frac(d):
    return f"1/{d}"


def table(name, folder=RESULTS):
    path = Path(folder) / name
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    for row in rows:
        for key, value in row.items():
            if value in ("", None):
                continue
            if value in ("True", "False"):
                row[key] = value == "True"  # a flag is a flag: as text every value would count as true
                continue
            try:
                row[key] = int(value) if value.lstrip("+-").isdigit() else float(value)
            except ValueError:
                pass
    return rows


def write(name, rows, folder=RESULTS):
    if rows:
        with (Path(folder) / name).open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def number(value, digits):
    """A difference with its sign. An interval end that is not zero but would print as 0, or with a
    zero as its last decimal, gets decimals up to three; one smaller than that prints as ≈0."""
    if float(value) == 0:
        return "0"
    for d in range(digits, 4):
        text = signed(value, d)
        if float(text.replace("−", "-")) != 0:
            return text
    return "≈0"


def how(data):
    """How a difference cell is to be read."""
    text = "点估计 [配对区间]，星号表示区间不含 0"
    if getattr(data, "tiny", False):
        text += "；端点印成 ≈0 表示它不为 0，只是绝对值小到按三位小数印不出来"
    return text


def pct(value, digits=2):
    return "—" if value in (None, "") else f"{100 * value:.{digits}f}"


def cell(value, metric):
    return "—" if value in (None, "") else (str(int(value)) if metric in ("micro", "fp", "tp") else pct(value))


def listing(items, sep="、"):
    return sep.join(items) if items else "无"


def grid(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                      *("| " + " | ".join(str(c) for c in row) + " |" for row in rows)])


def range_of(rows, key, digits=0):
    values = [float(r[key]) for r in rows if r[key] not in ("", None)]
    return lowhigh(values, digits) if values else "—"


class Data:
    def __init__(self, folder=RESULTS):
        folder = Path(folder)
        self.folder = folder
        self.curve = {(r["dataset"], r["fraction"], r["config"]): r for r in table("curve.csv", folder)}
        self.variants = {(r["dataset"], r["fraction"], r["config"]): r for r in table("variants.csv", folder)}
        self.iv = {(r["dataset"], r["fraction"], r["config"], r["comparator"], r["comparator_fraction"], r["metric"]): r
                   for r in table("intervals.csv", folder)}
        self.branch = {(r["dataset"], r["fraction"], r["route"]): r for r in table("branches.csv", folder)}
        self.gates = table("gates.csv", folder)
        self.cp = {(r["dataset"], r["fraction"], r["split"], r["definition"]): r for r in table("cp_distribution.csv", folder)}
        self.cost = table("cost.csv", folder)
        self.products = table("products.csv", folder)
        self.repeat = load(folder / "repeat.json") if (folder / "repeat.json").exists() else {}
        self.detectors = {r["source"]: r for r in table("reference_detectors.csv", folder)}
        self.timing_e007 = {(r["dataset"], r["cohort"]): r for r in table("reference_timing_e007.csv", folder)}
        self.fraction_info = {(r["dataset"], int(r["fraction"].split("/")[1])): r for r in table("fractions.csv", folder)}
        self.third = {(r["dataset"], r["on_products_of"], r["config"]): r for r in table("third.csv", folder)}
        self.scope = table("scope.csv", folder)
        self.grid = load(folder / "grid.json") if (folder / "grid.json").exists() else {}
        self.ties = load(folder / "tie_sensitivity.json") if (folder / "tie_sensitivity.json").exists() else {}
        self.tiny = any(0 < abs(100 * r[k] if r.get("metric") == "auroc" else r[k]) < 0.0005
                        for r in self.iv.values() for k in ("delta_low", "delta_high") if isinstance(r.get(k), float))

    def whole(self, ds):
        """The fractions of a dataset read on every product, in order."""
        return [d for d in self.fractions(ds) if not self.fraction_info.get((ds, d), {}).get("partial")] or self.fractions(ds)

    def fractions(self, ds, config=LEAD):
        return sorted(int(f.split("/")[1]) for (d, f, c) in self.curve if d == ds and c == config)

    def partial_note(self, ds):
        """Say which products were left out of the dataset and which fractions were read for some
        products only, if any."""
        out = []
        left = [r for r in self.scope if r["dataset"] == ds]
        if left:
            detail = "；".join(r["missing"] for r in left) if len(left) <= 2 else "各产品缺什么见 `scope.csv`"
            out.append("整个库不含 " + "、".join(r["product"] for r in left) + "：" + ("它在" if len(left) == 1 else "这些产品在")
                       + "截止前没有测完 " + detail + ("" if len(left) > 2 else "（`scope.csv`）")
                       + "。所有配置都在其余的产品上比较，1/3 处和全量输入也是。")
        cut = [f"{frac(d)}（{r['products']} 个产品）" for (name, d), r in sorted(self.fraction_info.items(), key=lambda item: item[0][1])
               if name == ds and r["partial"]]
        if cut:
            out.append("部分档只在一些产品上测完（原因见第 2 节）：" + "、".join(cut) + "。这些列的数字只含测完的产品，和同一行其他列不是同一批图，"
                       "不能横向比；这些档内部的比较（对 D、对各对照、对它在 1/3 处）都取同一批产品。图里不画这些档。")
        return "\n\n".join(out)

    def get(self, ds, d, config, metric):
        row = self.curve.get((ds, frac(d), config))
        return None if row is None else row[metric]

    def delta(self, ds, d, config, comparator, other, metric, variant=False):
        """Point difference, its interval and whether the interval leaves zero out. ``other`` is
        the comparator's fraction."""
        a = (self.variants if variant else self.curve).get((ds, frac(d), config))
        b = self.curve.get((ds, frac(other), comparator))
        if comparator == config and (ds, frac(d), comparator) in self.third:  # itself at 1/3, on the products of a partial fraction
            b = self.third[(ds, frac(d), comparator)]
        row = self.iv.get((ds, frac(d), config, "itself" if comparator == config else comparator, frac(other), metric))
        if a is None or b is None or row is None:
            return None
        point = a[metric] - b[metric]
        assert abs(point - row["delta"]) < 1e-9, (ds, d, config, comparator, metric)
        return point, row["delta_low"], row["delta_high"], row["excludes_zero"]

    def text(self, ds, d, config, comparator, other, metric, digits=0, variant=False):
        got = self.delta(ds, d, config, comparator, other, metric, variant)
        if got is None:
            return "—"
        scale = 100 if digits else 1
        body = f"{signed(scale * got[0], digits)} [{number(scale * got[1], digits)}, {number(scale * got[2], digits)}]"
        return body + ("*" if got[3] else "")


def route_counts(data):
    """Of the routes: how many are above or below a comparator at the same fraction with an
    interval that leaves zero out."""
    out = []
    for ds in DATASETS:
        for d in data.fractions(ds):
            for metric in METRICS:
                for comparator in COMPARATORS:
                    routes = OTHERS if comparator == LEAD else ROUTE_NAMES
                    got = [g for name in routes if (g := data.delta(ds, d, name, comparator, d, metric)) is not None]
                    if not got:
                        continue
                    out.append(dict(dataset=ds, fraction=frac(d), comparator=comparator, metric=metric, routes_compared=len(got),
                                    routes_above=sum(g[3] and g[0] > 0 for g in got), routes_below=sum(g[3] and g[0] < 0 for g in got),
                                    routes_undecided=sum(not g[3] for g in got)))
    write("route_counts.csv", out, data.folder)
    return {(r["dataset"], r["fraction"], r["comparator"], r["metric"]): r for r in out}


def timing(data):
    """Seconds per language answer against the kept rows, from the measured records."""
    rows = []
    for ds in DATASETS:
        cost = [r for r in data.cost if r["dataset"] == ds]
        for d in data.fractions(ds):
            here = [r for r in cost if r["stage"] == "readout" and r["arm"] in ARMS8 and r["fraction"] == frac(d)]
            if not here:
                continue
            fast = [r for r in cost if r["stage"] == "readout" and r["arm"] == "FASTV" and r["fraction"] == frac(d)]
            plain = [r for r in cost if r["stage"] == "readout" and r["arm"] in SELECT_ONLY and r["fraction"] == frac(d)]
            vision = [r["mean"] for r in cost if r["stage"] == "vision" and r["wave"] == here[0]["wave"]]
            full = data.timing_e007.get((ds, "test"), {})
            rows.append(dict(dataset=ds, fraction=frac(d), kept_rows_mean=data.get(ds, d, LEAD, "kept_rows_mean"),
                             language_seconds_per_answer=round(sum(r["mean"] for r in here) / len(here), 4),
                             answers=sum(r["count"] for r in here),
                             select_only_seconds_per_answer=round(sum(r["mean"] for r in plain) / len(plain), 4) if plain else "",
                             fastv_seconds_per_answer=round(sum(r["mean"] for r in fast) / len(fast), 4) if fast else "",
                             full_input_seconds_per_answer=full.get("readout_D", ""),
                             vision_seconds_per_image=round(sum(vision) / len(vision), 4) if vision else "", vision_answers=len(vision) and sum(r["count"] for r in cost if r["stage"] == "vision" and r["wave"] == here[0]["wave"])))
    write("timing.csv", rows, data.folder)
    return rows


def strongest(data, ds, d, metric, group):
    """The configuration of ``group`` with the highest reading at one fraction, and that reading.
    Chosen on the test set, which favours the comparator."""
    here = {name: value for name in group if (value := data.get(ds, d, name, metric)) is not None}
    return max(here, key=here.get) if here else None


def rivals(data, ds, fracs):
    """Per fraction: the lead route against the strongest paper baseline and the strongest of our
    own fixed selections, on the count of micro-defect hits."""
    rows = []
    for d in fracs:
        cells = [frac(d)]
        for group in (PAPER, OWN):
            best = strongest(data, ds, d, "micro", group)
            cells += [f"{best}（{cell(data.get(ds, d, best, 'micro'), 'micro')}）", data.text(ds, d, LEAD, best, d, "micro")] \
                if best else ["—", "—"]
        rows.append(cells)
    return rows


TIE_COLUMNS = ("micro", "micro_on_cut", "micro_on_cut_equal", "micro_on_cut_alarmed", "micro_tie_sd", "fp", "normal_on_cut",
               "normal_on_cut_equal", "normal_on_cut_alarmed", "normal_tie_sd")


def tie_rows(data):
    """``ties.csv``: for the lead route, the full input and the two strongest comparators of every
    fraction, how many of the micro hits and of the false alarms come from readings that lie on the
    threshold's grid point, the standard deviation that comes with deciding them by last-bit noise
    (``e008.collect.tie_counts``), and the same for the lead route's difference to a comparator."""
    rows = []
    for ds in DATASETS:
        for d in data.fractions(ds):
            lead = data.curve.get((ds, frac(d), LEAD))
            if lead is None or "micro_tie_sd" not in lead:
                continue
            names = [LEAD, "D", *(b for group in (PAPER, OWN) if (b := strongest(data, ds, d, "micro", group)))]
            for config in dict.fromkeys(names):
                row = data.curve.get((ds, frac(d), config))
                if row is None:
                    continue
                mine = dict(dataset=ds, fraction=frac(d), config=config, **{key: row[key] for key in TIE_COLUMNS},
                            difference_micro_tie_sd="", difference_fp_tie_sd="")
                if config not in (LEAD, "D"):
                    mine.update(difference_micro_tie_sd=round(math.hypot(lead["micro_tie_sd"], row["micro_tie_sd"]), 3),
                                difference_fp_tie_sd=round(math.hypot(lead["normal_tie_sd"], row["normal_tie_sd"]), 3))
                rows.append(mine)
    write("ties.csv", rows, data.folder)
    return rows


def tie_table(data, ds, rows):
    """The table of ``tie_rows`` for one dataset."""
    mine = [r for r in rows if r["dataset"] == ds]
    if not mine:
        return ""
    body = [[r["fraction"], r["config"], r["micro"], r["micro_on_cut"], r["micro_on_cut_equal"], r["micro_on_cut_alarmed"],
             f"{r['micro_tie_sd']:.1f}", r["fp"], r["normal_on_cut"], r["normal_on_cut_equal"], r["normal_on_cut_alarmed"],
             f"{r['normal_tie_sd']:.1f}",
             "—" if r["difference_micro_tie_sd"] == "" else f"{r['difference_micro_tie_sd']:.1f} / {r['difference_fp_tie_sd']:.1f}"]
            for r in mine]
    return ("**读数恰好在阈值那一点上的测试图。** 模型的读数落在 1/8 的网格上，阈值是其中一个网格点。测试图的读数正好落在这一点上时，"
            "只有大于阈值才报警，而它们与阈值谁大谁小由末位的浮点噪声决定：与阈值逐位相同的不报警，其余的大约按同一产品校准图在这一点上"
            "高于阈值的比例报警。下表是首选路由、全量输入 D 和两个最强对照（按微小检出挑，同摘要的表）里，微小检出和误报中有多少张是"
            "这样报出来的，以及这一部分的随机性折合的标准差（只对与阈值不相同的那些计，按校准图里高于阈值的比例算，偏保守）。"
            "最后一列是首选路由减去该对照时两边的这一项合起来的标准差（微小检出 / 误报）：按两边互不相关相加，"
            "而同一张图两边常走同一个动作、两边的这一项同起同落，所以它是上界；配对区间不含这一项。`ties.csv`。\n\n" +
            grid(["保留", "配置", "微小检出", "读数在阈值点上", "其中与阈值相同", "其中报警", "标准差", "误报", "读数在阈值点上",
                  "其中与阈值相同", "其中报警", "标准差", "对首选路由的差：标准差（上界）"], body))


def summary(data, counts, ties=()):
    out = []
    for ds in DATASETS:
        fracs = data.whole(ds)  # the summary shows the fractions read on every product
        if not fracs:
            continue
        head = data.curve[(ds, frac(data.whole(ds)[0]), LEAD)]
        full = data.curve.get((ds, frac(data.whole(ds)[0]), "D"))
        if full:
            out.append(f"**{NAME[ds]}。** 全量输入 D：微小检出 {cell(full['micro'], 'micro')}、误报 {cell(full['fp'], 'fp')}、"
                       f"宏 AUROC {pct(full['auroc'])}、宏 AP {pct(full['ap'])}。测试集里微小图 {thousands(head['micro_n'])} 张，"
                       f"正常图 {thousands(head['normal_n'])} 张，全部阳性图 {thousands(head['positive_n'])} 张。")
        rows = []
        for d in fracs:
            row = data.curve[(ds, frac(d), LEAD)]
            rows.append([frac(d), f"{row['kept_rows_min']}–{row['kept_rows_max']}", cell(row["micro"], "micro"), cell(row["fp"], "fp"),
                         pct(row["auroc"]), pct(row["ap"]), data.text(ds, d, LEAD, "D", d, "micro"), data.text(ds, d, LEAD, "D", d, "fp"),
                         data.text(ds, d, LEAD, "D", d, "auroc", digits=2)])
        out.append(f"首选路由 {LEAD} 在各压缩比下的读数。后三列是对 D 的差：{how(data)}。\n\n" +
                   grid(["保留", "每图保留行数", "微小检出", "误报", "宏 AUROC", "宏 AP", "对 D 的微小检出差", "对 D 的误报差",
                         "对 D 的 AUROC 差（百分点）"], rows))
        rows = rivals(data, ds, fracs)
        if any(c != "—" for r in rows for c in r[1:]):
            out.append(f"同一档上，{LEAD} 对读数最高的论文基线、读数最高的自家固定动作（AP192、ST、AN）的微小检出差。"
                       f"“最高”是按测试集的微小检出挑的，这对对照有利。" + how(data) + "。\n\n" +
                       grid(["保留", "读数最高的论文基线（微小检出）", "首选路由减它", "读数最高的自家固定动作（微小检出）", "首选路由减它"], rows))
        lead = [r for r in ties if r["dataset"] == ds and r["config"] == LEAD]
        if lead:
            out.append("- 配对区间只含重抽的不确定度。微小检出和误报里有少数几张是读数恰好在阈值那一点上的图报的警，报不报警由末位的浮点噪声决定："
                       f"{LEAD} 微小检出里这一项折合标准差在各档为 {range_of(lead, 'micro_tie_sd', 1)} 张，误报里为 "
                       f"{range_of(lead, 'normal_tie_sd', 1)} 张（第 5 节）。")
        for metric, more, less in (("micro", "微小检出更多", "微小检出更少"), ("fp", "误报更多", "误报更少"), ("auroc", "AUROC 更高", "AUROC 更低")):
            above = [frac(d) for d in fracs if (g := data.delta(ds, d, LEAD, "D", d, metric)) and g[3] and g[0] > 0]
            below = [frac(d) for d in fracs if (g := data.delta(ds, d, LEAD, "D", d, metric)) and g[3] and g[0] < 0]
            open_ = [frac(d) for d in fracs if (g := data.delta(ds, d, LEAD, "D", d, metric)) and not g[3]]
            out.append(f"- {LEAD} 对全量输入 D：{more}且区间不含 0 的档：{listing(above)}；{less}且区间不含 0 的档：{listing(below)}；"
                       f"区间含 0 的档：{listing(open_)}。")
        rows = []
        for comparator in (*OWN, *PAPER):
            cells = [comparator, NOTE.get(comparator, "")]
            for d in fracs:
                row = counts.get((ds, frac(d), comparator, "micro"))
                cells.append(f"{row['routes_above']} / {row['routes_compared']}"
                             if row and data.get(ds, d, comparator, "micro") is not None else "—")
            if any(c != "—" for c in cells[2:]):
                rows.append(cells)
        if rows:
            out.append("7 条路由里，微小检出高于同一档上的对照、且区间不含 0 的条数 / 可比的条数。各档全部指标见 `route_counts.csv`。\n\n" +
                       grid(["对照", "类别", *(frac(d) for d in fracs)], rows))
        parts = []
        for d in fracs:
            got = [g for name in OTHERS if (g := data.delta(ds, d, name, LEAD, d, "micro")) and g[3]]
            parts.append(f"{frac(d)} 为 {sum(g[0] > 0 for g in got)} 条更高、{sum(g[0] < 0 for g in got)} 条更低")
        out.append(f"- 其余 6 条路由对 {LEAD} 的微小检出，区间不含 0 的条数：" + "；".join(parts) + "。")
        if data.partial_note(ds):
            out.append(data.partial_note(ds) + "摘要只列全部产品都测完的档，这样的档见第 3–6 节。")
    return "\n\n".join(out)


def readings(data, ds, metric):
    fracs = data.fractions(ds)
    rows = []
    for config in SHOWN:
        cells = [config, NOTE.get(config, "")]
        for d in fracs:
            cells.append(cell(data.get(ds, d, config, metric), metric))  # the full input on the products of that column
        if any(c != "—" for c in cells[2:]):
            rows.append(cells)
    return grid(["配置", "类别", *(frac(d) for d in fracs)], rows)


def lead_table(data, ds, metric, digits):
    """The lead route against each comparator at the same fraction: point [paired interval]."""
    rows = []
    for comparator in COMPARATORS[1:]:
        cells = [comparator, NOTE.get(comparator, "")]
        for d in data.fractions(ds):
            cells.append("—" if data.get(ds, d, comparator, metric) is None
                         else data.text(ds, d, LEAD, comparator, d, metric, digits=digits))
        if any(c != "—" for c in cells[2:]):
            rows.append(cells)
    return rows


def done_what(data):
    def where(config, skip=()):
        lists = ["、".join(frac(d) for d in data.fractions(ds, config) if d not in skip) or "没有测" for ds in DATASETS]
        return lists[0] if lists[0] == lists[1] else f"VisA 上 {lists[0]}，MVTec AD 上 {lists[1]}"
    sets = sorted(set(data.fractions("VisA", "SETS")) | set(data.fractions("MVTec", "SETS")))
    return "\n".join([
        "把 E007 每图保留 round(N/3) 行改成保留 round(N/d) 行，在 VisA 和 MVTec AD 的原始分辨率下重跑 E006 保留的 9 个固定选格动作，"
        "并加上论文里的行选择基线；7 条路由不单独推理，用这些回答回放。只重跑和梳理，没有调参。",
        "- 全量输入 D 和 1/3 处 9 个固定动作的读数取自 E007，其余都是本轮新测。9 个固定动作在 " + where(LEAD, skip=(3,)) + " 新测；"
        + (f"SETS 在 {where('SETS')}" if sets else "SETS 没有测")
        + ("。" if 3 in sets else "（SETS 在 1/3 处没有测，E007 没有它的读数）。"),
        "- 论文基线：Random、Uniform、Token norm、DivPrune 在 " + where("RAND") + "，FastV 在 " + where("FASTV")
        + "。它们都是按论文在本机重写的，不是作者的代码。"])


def intervals_section(data, counts, ties=()):
    out = []
    for ds in DATASETS:
        fracs = [d for d in data.fractions(ds) if (ds, frac(d), LEAD, "D", frac(d), "micro") in data.iv]
        if not fracs:
            continue
        out.append(f"### {NAME[ds]}\n\n{data.partial_note(ds)}")
        table = tie_table(data, ds, ties)
        if table:
            out.append(table)
        for metric, words, digits in (("micro", "微小检出", 0), ("fp", "误报", 0), ("auroc", "AUROC（百分点）", 2), ("ap", "AP（百分点）", 2)):
            rows = [[name, *(data.text(ds, d, name, "D", d, metric, digits=digits) for d in fracs)] for name in ROUTE_NAMES]
            out.append(f"**路由对全量输入 D 的{words}差。** {how(data)}。\n\n" +
                       grid(["路由", *(frac(d) for d in fracs)], rows))
        rows = [[name, *("—" if d == 3 else data.text(ds, d, name, name, 3, "micro") for d in fracs)] for name in ROUTE_NAMES]
        out.append("**路由对它自己在 1/3 处的微小检出差。** 读法同上；1/3 一列是它自己。\n\n" +
                   grid(["路由", *(frac(d) for d in fracs)], rows))
        rows = []
        for comparator in COMPARATORS:
            cells = [comparator, "其余 6 条路由" if comparator == LEAD else NOTE.get(comparator, "")]
            for d in fracs:
                row = counts.get((ds, frac(d), comparator, "micro"))
                here = comparator == LEAD or data.get(ds, d, comparator, "micro") is not None
                cells.append(f"{row['routes_above']} 高 / {row['routes_below']} 低" if row and here else "—")
            if any(c != "—" for c in cells[2:]):
                rows.append(cells)
        out.append("**路由对同一档上的对照（微小检出）。** 每格是差值区间不含 0 的路由条数：高于对照 / 低于对照。"
                   "对照是 P61_160510 时只数其余 6 条路由。各档全部指标见 `route_counts.csv`。\n\n" +
                   grid(["对照", "类别", *(frac(d) for d in fracs)], rows))
    return "\n\n".join(out)


def route_section(data):
    out = []
    for ds in DATASETS:
        fracs = data.fractions(ds)
        if not fracs:
            continue
        out.append(f"### {NAME[ds]}")
        rows = []
        for d in fracs:
            gates = [r for r in data.gates if r["dataset"] == ds and r["fraction"] == frac(d)]
            follows = data.cp.get((ds, frac(d), "cal", "follows_kept_rows"), {})
            image = data.cp.get((ds, frac(d), "cal", "image_as_e007"), {})
            if gates:
                rows.append([frac(d), range_of(gates, "kept_rows"), range_of(gates, "prefix_41"), range_of(gates, "prefix_178"),
                             range_of(gates, "prefix_180"), range_of(gates, "swaps_1"), range_of(gates, "swaps_4"),
                             "—" if not follows else f"{follows['median']:.4f}", pct(follows.get("share_at_or_above_gate"), 1),
                             pct(image.get("share_at_or_above_gate"), 1)])
        if rows:
            out.append("**按比例换算后，各档实际取到的位置和门限**（各产品的范围），以及两种读法下 CP31 在正常校准图上的分布。"
                       f"门限 u 是 {CENTER:.4f}，没有重调。\n\n" +
                       grid(["保留", "保留行数", "位置 41→", "位置 178→", "位置 180→", "换格数 1→", "换格数 4→",
                             "CP31 中位数（按行取）", "CP31 ≥ u 的占比 %（按行取）", "CP31 ≥ u 的占比 %（按图取）"], rows))
        rows = []
        for name in (LEAD, "P58_95916"):
            for d in fracs:
                row = data.branch.get((ds, frac(d), name))
                if row:
                    rows.append([name, frac(d), *(pct(row[key], 1) for key, _ in BRANCHES), pct(row["same_arm_as_third"], 1)])
        if rows:
            out.append("**路由的分支占比（%，测试图）** 和与 1/3 处走同一支的图占比。\n\n" +
                       grid(["路由", "保留", *(label for _, label in BRANCHES), "与 1/3 同支"], rows))
        rows = []
        for name in ROUTE_NAMES:
            cells = [name]
            for d in fracs:
                mine = data.variants.get((ds, frac(d), f"{name}@cp_image"))
                if mine is None:
                    cells.append("—")
                elif d == 3:
                    cells.append(cell(mine["micro"], "micro"))
                else:
                    cells.append(f"{cell(mine['micro'], 'micro')}（{data.text(ds, d, f'{name}@cp_image', name, d, 'micro', variant=True)}）")
            if any(c != "—" for c in cells[1:]):
                rows.append(cells)
        if rows:
            out.append("**CP31 按图取（E007 的搬法，变体 `cp_image`）时路由的微小检出。** 括号里是对默认（按行取）的差，"
                       f"{how(data)}；1/3 处两种读法相同。\n\n" + grid(["路由", *(frac(d) for d in fracs)], rows))
        rows, higher, lower = [], [], []
        for name in ROUTE_NAMES:
            cells = [name]
            for d in fracs:
                mine = data.variants.get((ds, frac(d), f"{name}@cp_image"))
                if mine is None:
                    cells.append("—")
                elif d == 3:
                    cells.append(pct(mine["auroc"]))
                else:
                    got = data.delta(ds, d, f"{name}@cp_image", name, d, "auroc", variant=True)
                    cells.append(f"{pct(mine['auroc'])}（{data.text(ds, d, f'{name}@cp_image', name, d, 'auroc', digits=2, variant=True)}）")
                    if got and got[3]:
                        (higher if got[0] > 0 else lower).append(f"{name} 在 {frac(d)}")
            if any(c != "—" for c in cells[1:]):
                rows.append(cells)
        if rows:
            out.append("**CP31 按图取时路由的宏 AUROC。** 括号里是对默认（按行取）的差，" + f"{how(data)}；1/3 处两种读法相同。\n\n" +
                       grid(["路由", *(frac(d) for d in fracs)], rows) +
                       f"\n\n按图取更高且区间不含 0 的：{listing(higher)}；更低且区间不含 0 的：{listing(lower)}。")
    return "\n\n".join(out)


def products_section(data):
    out = []
    for ds in DATASETS:
        fracs = data.fractions(ds)
        if not fracs or not data.products:
            continue
        order = list(dict.fromkeys(r["product"] for r in data.products if r["dataset"] == ds and r["config"] == LEAD))
        rows = []
        for product in order:
            cells = [product]
            for d in fracs:
                row = next((r for r in data.products if r["dataset"] == ds and r["fraction"] == frac(d)
                            and r["product"] == product and r["config"] == LEAD), None)
                cells.append("—" if row is None or row["micro"] == 0 else f"{row['micro_hit']}/{row['micro']}")
            rows.append(cells)
        out.append(f"**{NAME[ds]}：{LEAD} 各产品的微小检出 / 微小图数。** 全部配置见 `products.csv`。\n\n" +
                   grid(["产品", *(frac(d) for d in fracs)], rows))
    return "\n\n".join(out)


def detectors_table(data):
    if not data.detectors:
        return ""
    rows = []
    for ds in DATASETS:
        key = "VisA" if ds == "VisA" else "MVTec"
        for source, row in data.detectors.items():
            rows.append([NAME[ds], source, row[f"{key}_micro"], row[f"{key}_fp"], pct(row[f"{key}_AUROC"]), pct(row[f"{key}_AP"])])
    return ("**专用检测器在 E006 的读数**（同一划分和阈值规则，读数取自 `reference_detectors.csv`）。它们的输入是 672² 和 224²，"
            "不经过 Qwen，也没有保留行数；只作参照线，与本表不同条件。\n\n" +
            grid(["库", "检测器", "微小检出", "误报", "宏 AUROC", "宏 AP"], rows))


def timing_section(data, rows):
    if not rows:
        return ""
    body = []
    for ds in DATASETS:
        mine = [r for r in rows if r["dataset"] == ds]
        if not mine:
            continue
        body.append(f"**{NAME[ds]}。**\n\n" + grid(
            ["保留", "每图保留行数", "主通道 10 个动作：语言读出秒 / 次", "回答数", "只选行的 4 个论文基线：秒 / 次",
             "FastV：秒 / 次", "全量输入 D：秒 / 次（E007）", "视觉塔：秒 / 图"],
            [[r["fraction"], r["kept_rows_mean"], f"{r['language_seconds_per_answer']:.3f}", thousands(r["answers"]),
              "—" if r["select_only_seconds_per_answer"] == "" else f"{r['select_only_seconds_per_answer']:.3f}",
              "—" if r["fastv_seconds_per_answer"] == "" else f"{r['fastv_seconds_per_answer']:.3f}",
              f"{r['full_input_seconds_per_answer']:.3f}", f"{r['vision_seconds_per_image']:.2f}"] for r in mine]))
    return ("压缩只减少语言模型的输入行，视觉塔对每种方法都处理全部行，这一段时间不随压缩比变。下表是实测的单次语言读出时间"
            "（同一张卡、批大小 1、输入为提示词加保留的行；各行是全部已测图像上的平均），不是端到端时延，也不据此推墙钟加速比。"
            "FastV 一列是从第 3 层起算的读出时间；它为了选行先把前两层走完，这段时间计在选行里，不在这一列。\n\n" + "\n\n".join(body))


def scale_section(data):
    path = RUNS / "scale.json"
    if not path.exists():
        return "规模、GPU 小时和挂钟时间在收尾时写入（`runs/scale.json`）。"
    s = load(path)
    of = s.get("images_of", {})
    parts = [f"测了 {thousands(s['images'])} 张图（VisA {thousands(of.get('VisA', 0))} 张，MVTec AD {thousands(of.get('MVTec', 0))} 张），"
             f"每图每个压缩比、每个动作各读出一次，共 {thousands(s['answers'])} 次语言回答（"
             + "，".join(f"{WAVE.get(w, w)} {thousands(n)} 次" for w, n in s["answers_by_wave"].items()) + "）。"]
    wasted = s.get("superseded", {})
    free = s.get("cards_set_free", {})
    set_free = (f"，{free['since'][5:16]} 起 {'、'.join(str(c) for c in free['cards'])} 号卡按用户的要求让给别的实验，本实验只用其余 "
                f"{8 - len(free['cards'])} 张；这些卡上随后的占位进程是替用户占的，不计入本实验" if free.get("cards") else "")
    parts.append(
        f"gpu41 的 RTX 3090（开跑时用 8 张{set_free}）：E008 的 worker 占卡的窗口合计 {s['worker_hours']:.3f} GPU 小时，小试 {s['other_hours']:.3f} GPU 小时，"
        f"开跑前按要求用真实负载占卡 {s['hold_hours']:.3f} GPU 小时，共 {s['gpu_hours']:.3f} GPU 小时。"
        + (f"其中第一版代码跑的 {wasted['windows']} 个窗口（{wasted['hours']:.3f} GPU 小时、{wasted['images']:,} 张图）"
           "因为 CP31 改成随保留行数取而作废重跑，建好的正常库保留。" if wasted.get("images") else "")
        + (f"窗口里有 {s['windows_without_record']} 个的 worker 崩溃时没有写退出记录，时长按启动时刻到日志最后一行计。"
           if s.get("windows_without_record") else ""))
    for c in s.get("cancelled", []):
        parts.append(f"{WAVE.get(c['wave'], c['wave'])} 这一波 {c['at'][5:16]} 按用户的决定取消：排进去的 {thousands(c['images'])} 张图没有测完，"
                     f"取消前测完的 {thousands(s['images_by_wave'].get(c['wave'], 0))} 张图的读数保留。")
    never = s.get("never_started", {})
    parts.append(f"主通道 {s['core_started'][5:16]} 开跑，最后一个分片 {s['all_finished'][5:16]} 结束；{s.get('stop_after', '')[5:16]} 之后不再领新分片"
                 + (f"，停领时还有 {never['shards']} 个分片（{thousands(never['images'])} 张图）没有排上" if never.get("shards") else "") + "。"
                 "逐分片、逐窗口和账目见 `runs/index.csv`、`runs/gpu_windows.csv`、`runs/ledger.md`。")
    return "\n\n".join(parts)


def observations(data, counts):
    """What the tables say, computed; the reading written by hand follows it (``INTERPRETATION``)."""
    out = []
    for ds in DATASETS:
        fracs = data.fractions(ds)
        if not fracs:
            continue
        lines = []
        # 1. where the lead route leaves its reading at 1/3
        for words, metric in (("AUROC", "auroc"), ("微小检出", "micro")):
            got = {d: data.delta(ds, d, LEAD, LEAD, 3, metric) for d in fracs if d != 3}
            lower = [frac(d) for d, g in got.items() if g and g[3] and g[0] < 0]
            higher = [frac(d) for d, g in got.items() if g and g[3] and g[0] > 0]
            lines.append(f"{LEAD} 的 {words} 低于它在 1/3 处的读数、区间不含 0 的档：{listing(lower)}；高于、区间不含 0 的档：{listing(higher)}。")
        # 2. against the strongest comparator on macro AUROC (the counts are in the summary's table)
        for group, label in ((PAPER, "论文基线里"), (OWN, "自家固定动作里（AP192、ST、AN 中）")):
            parts = []
            for d in fracs:
                best = strongest(data, ds, d, "auroc", group)
                if best is None:
                    continue
                got = data.delta(ds, d, LEAD, best, d, "auroc")
                difference = "—" if got is None else (
                    f"{signed(100 * got[0], 2)} [{number(100 * got[1], 2)}, {number(100 * got[2], 2)}]" + ("*" if got[3] else ""))
                parts.append(f"{frac(d)} 是 {best}（{pct(data.get(ds, d, best, 'auroc'))}），{LEAD} 对它的差是 {difference} 个百分点")
            if parts:
                lines.append(f"{label}宏 AUROC 最高的：" + "；".join(parts) + "。")
        out.append(f"**{NAME[ds]}。**\n\n" + "\n".join("- " + line for line in lines)
                   + ("\n\n" + "\n".join(INTERPRETATION[ds]) if INTERPRETATION.get(ds) else "")
                   + (f"\n\n{data.partial_note(ds)}" if data.partial_note(ds) else ""))
    return "\n\n".join(out)


def limits(data):
    tail = ""
    if data.grid:
        total = sum(v["readings"] for v in data.grid.values())
        off = sum(v["off_grid"] for v in data.grid.values())
        tail = (f"- 模型给出的 yes 与 no 的对数概率之差落在 1/8 的网格上：本轮新测的读数（"
                + "，".join(f"{NAME[ds]} {thousands(v['readings'])} 个" for ds, v in data.grid.items())
                + f"）里，离最近网格点超过 10⁻⁴ 的有 {off} 个（`grid.json`）。")
        lead = [data.curve[key] for ds in DATASETS for d in data.fractions(ds)
                if isinstance(data.curve.get(key := (ds, frac(d), LEAD), {}).get("micro_tie_sd"), float)]
        if lead:
            tail += ("阈值规则是取校准读数的第 ⌈0.95n⌉ 小者、大于它才报警，E007 起沿用。测试图的读数正好落在阈值那一点上时，"
                     "与阈值逐位相同的不报警，其余的报不报警由这点噪声决定（其中不少是逐位相同的）。"
                     "按同一产品校准图在这一点上高于阈值的比例折算，"
                     f"{LEAD} 的微小检出里这一项折合标准差在各档为 {range_of(lead, 'micro_tie_sd', 1)} 张，误报里为 "
                     f"{range_of(lead, 'normal_tie_sd', 1)} 张；两个配置的差要把两边的合起来（第 5 节的表），配对区间不含这一项。"
                     "E005–E007 的计数按同一规则算，也应带着这一项，这里没有量化。")
        if data.ties:
            tail += (f"作对照，把同点读数都当成相同的数重算一遍（这一点上的图一概不报警）：{thousands(data.ties['cells'])} 个读数格里有 "
                     f"{data.ties['changed']} 个变了，微小检出和误报最多少 {data.ties['worst_count']} 张（{data.ties['where']}）。"
                     "这是换了一个工作点（误报率降到 5% 以下），不是现在的数的误差。同一遍重算里 AUROC 最多变 "
                     f"{100 * data.ties['auroc_gap']:.2f} 个百分点、AP 最多变 {100 * data.ties['ap_gap']:.2f} 个百分点"
                     "（`tie_sensitivity.json`，含只在部分产品上测完的档）。")
    info = data.folder / "intervals_info.json"
    many = ""
    if info.exists():
        i = load(info)
        many = (f"- 配对区间各自按 95% 算，没有做多重比较的校正：全表 {thousands(i['rows'])} 个区间里 {thousands(i['excluding_zero'])} 个不含 0。"
                "即使没有任何真实差别，也会有一部分区间不含 0；单个带星号的格子不足为凭，要看同一行、同一列是否一致。"
                "例如 MVTec AD 上首选路由对 D 的微小检出只有 1/8 一档带星号，应当读作“和 D 相当”。\n")
    tail += "\n- 显卡上的浮点结果不是每张图都逐位可重复：极少数图的信号在最后几位上与 E007 的记录不同（见 `repeat.json`）。"
    return """- 所有数字读自同一批测试图。路由规则、门限和基线的移植方式都是在 E006 里看着这批图（672²）定下来的，本轮没有新的独立样本，也没有重调任何参数。
- 论文基线都是按论文在本机重写的，没有和官方代码逐位核对（SETS、DivPrune、FastV、AnoPrune 表 3 的三个对照）。Random、Uniform、Token norm、DivPrune、FastV 不用产品正常库，路由和 9 个固定动作用；它们之间的差同时含这两个因素。
- 压缩比按“保留 N 分之几”表述并四舍五入到整数行，1/5 的行数不是整数比例。Uniform 网格的行数是最接近 k 的 p×q，与 k 差一到几行（`curve.csv` 里它那几行的保留行数是实际值）。
- CP31 改成随保留行数取之后，门限 u 没有重调，集中度的分布随档整体偏移，所以路由各支的占比随档变化。这是换算的结果，不是调参。E007 那种按图取的读法作为变体一并给出。
- 换格数门限在 k ≤ 71 时都取整成 1，P61 的上支判定在这一档起退化。
- 1/3 的读数来自 E007 的另一次运行：SETS 和没有列出的对照在这一档照实留空。
- 计时只量了单次语言读出，不是端到端时延。
- 专用检测器只引 E006 在 672²、224² 输入下的读数，没有在原始分辨率下重跑。
""" + many + tail


def intervals_info(data):
    """``intervals_info.json``: how many paired intervals there are and how many leave zero out."""
    out = dict(rows=len(data.iv), excluding_zero=sum(bool(r["excludes_zero"]) for r in data.iv.values()))
    (data.folder / "intervals_info.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out


def evidence_section(data):
    lines = ["- 运行记录：逐分片 `runs/index.csv`（含每个分片输出文件的 SHA-256），逐窗口 `runs/gpu_windows.csv`，资源账 `runs/ledger.md`、`runs/scale.json`，"
             "校准闸 `runs/gate.json`，各波 `runs/waves.jsonl`，收尾检查 `runs/checks.csv`。",
            "- 逐图分数 `scores_VisA.csv`、`scores_MVTec.csv` 不进 Git，留在 gpu41 的本目录，字节数和 SHA-256 记在推理运行记录的 evidence 里（`results/runs/`）。删掉运行目录后，报告只凭仓库里的汇总表重算（`python -m e008.report`）；重算配对区间（`python -m e008.intervals`）和逐图核对的测试（`tests/test_collect.py`）要用这两份表。"
                + ("`third.csv` 是 1/3 在被截断那几档的产品上的读数。" if data.third else "")]
    if data.repeat:
        for ds, r in data.repeat.items():
            if r["signals_compared"]:
                lines.append(f"- {NAME[ds]}：{thousands(r['signals_compared'])} 个信号与 E007 的记录比对，"
                             f"{r['signals_not_identical']} 个不逐位相同，最大相差 {r['signals_max_gap']:.1e}。")
    for name in ("pilot-gpu0", "pilot-gpu1", "gate", "tests", "review", "fastv", "all_path"):
        path = RUNS / f"{name}.json"
        if path.exists():
            record = load(path)
            flat = ", ".join(f"{k}={v}" for k, v in sorted(record.items()) if not isinstance(v, (dict, list))) \
                if isinstance(record, dict) else str(record)
            lines.append(f"- `{name}.json`：{flat[:400].rsplit(', ', 1)[0] if len(flat) > 400 else flat}")
    return "\n".join(lines)



def cleanup_section():
    path = RUNS / "cleanup.json"
    return "运行目录 `.tmp/e008/` 已删除，记录见 `runs/cleanup.json`。" if path.exists() else "运行目录 `.tmp/e008/` 在收尾时删除。"


def render(folder=RESULTS, out=None):
    data = Data(folder)
    counts = route_counts(data)
    ties = tie_rows(data)
    intervals_info(data)
    time_rows = timing(data)
    parts = ["# E008 结果报告：原始分辨率下不同压缩比的选格方案与基线", "",
             "## 摘要", "", summary(data, counts, ties), "",
             "## 1. 做了什么", "", done_what(data), "",
             "搬法的逐项说明（哪些量随保留行数走、哪些不变）见[计划](../PLAN.md)第 3 节。", "",
             "## 2. 规模与耗时", "", scale_section(data), "",
             "## 3. 各压缩比下的读数", ""]
    for ds in DATASETS:
        if not data.fractions(ds):
            continue
        parts += [f"### {NAME[ds]}", "", data.partial_note(ds), ""]
        for metric in SHOWN_METRICS:
            parts += [f"**{LABEL[metric]}**（计数是测试集上的张数，AUROC、AP 是各产品等权平均的百分数）\n\n" + readings(data, ds, metric), ""]
        for kind, caption in (("curve", "首选路由、自家固定动作和论文基线随保留比例的变化；蓝色带是其余 6 条路由的范围"),
                              ("fixed", "路由的各个组成部分随保留比例的变化")):
            if (Path(folder) / "figures" / f"{kind}_{ds}.svg").exists():
                parts += [f"![{NAME[ds]}：{caption}](figures/{kind}_{ds}.svg)", ""]
    parts += ["逐产品、逐配置的读数在 `products.csv`；X 动作和 A5 动作是路由的组成部分。", "",
              "## 4. 首选路由对各对照的差", "",
              f"对照取同一档上的读数。每格是 {LEAD} 减去对照：{how(data)}。", ""]
    for ds in DATASETS:
        if not data.fractions(ds):
            continue
        parts += [f"### {NAME[ds]}", "", data.partial_note(ds), ""]
        for metric, words, digits in (("micro", "微小检出", 0), ("fp", "误报", 0), ("auroc", "宏 AUROC（百分点）", 2), ("ap", "宏 AP（百分点）", 2)):
            rows = lead_table(data, ds, metric, digits)
            if rows:
                parts += [f"**{words}。**\n\n" + grid(["对照", "类别", *(frac(d) for d in data.fractions(ds))], rows), ""]
        if (Path(folder) / "figures" / f"rivals_{ds}.svg").exists():
            parts += [f"![{NAME[ds]}：首选路由减去 D、减去最强的对照。竖线是 95% 配对区间，空心点表示区间含 0；"
                      f"“最强”按测试集的微小检出挑](figures/rivals_{ds}.svg)", ""]
    parts += ["其余路由对同一对照的差在 `intervals.csv`（`config`、`comparator` 两列）。", "",
              "## 5. 配对区间与阈值那一点上的读数", "",
              "区间来自 E006 的配对重抽（产品内按标签分层整组重抽，校准组另抽并重定阈值，2,000 次，seed 42），所有压缩比、配置共用同一组重抽。"
              "计数在产品间合并，AUROC 和 AP 是产品等权平均。", "", intervals_section(data, counts, ties), "",
              "## 6. 路由的分支和 CP31 的两种读法", "", route_section(data), "",
              "## 7. 逐产品", "", products_section(data), "",
              "## 8. 参照：专用检测器", "", detectors_table(data), "",
              "## 9. 计时", "", timing_section(data, time_rows), "",
              "## 10. 梳理", "", observations(data, counts), "",
              "## 11. 限制", "", limits(data), "",
              "## 12. 复现与证据", "", evidence_section(data), "",
              "## 13. 清理", "", cleanup_section(), ""]
    text = "\n".join(parts)
    legend = "；端点印成 ≈0 表示它不为 0，只是绝对值小到按三位小数印不出来"
    if text.count("≈0") == text.count(legend):  # no cell prints ≈0: the legend would only be noise
        text = text.replace(legend, "")
    target = Path(out) if out else Path(folder) / "REPORT.md"
    target.write_text(text, encoding="utf-8")
    return target


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    target = render()
    log("report", target)
    if a.verify:
        missing = verify(target, (RESULTS, RUNS, EXP / "configs"))
        log("numbers without a source:", len(missing))
        for token in missing:
            print("  ", token)

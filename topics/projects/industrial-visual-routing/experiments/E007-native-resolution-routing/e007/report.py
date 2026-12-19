"""Render results/REPORT.md from the result tables, and check that every number in it can be
found in results/, runs/ or configs/.

    python -m e007.report --results <folder> [--runs <folder>] [--out <file>]
    python -m e007.report --verify       # numbers of results/REPORT.md that no table contains

The prose is in report.md.in next to this file. ``{{name}}`` and ``{{name:arg}}`` are filled
from the Tables class, so every table and every quoted figure comes from a CSV and nothing is
typed twice. The two prose sections, ``summary`` and ``observations``, are assembled here as
well: every figure in them is read off the tables, and what a sentence takes for granted is
asserted before the sentence is written.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

from .common import DATASETS, EXP, HERE, log
from .tables import POOL

ORDER = ("P61_160510", "P61_36231", "P61_160690", "P61_36096", "P58_95916", "P58_15776", "P53_72463",
         "X_RO_2_LR", "X_RO_2_FO", "X_OO_8_FR", "X_OO_8_FO", "A5_side_3", "A5_side_5", "AP192", "ST", "AN", "D")
ROUTES = ORDER[:7]
ARMS = ORDER[7:]
ACTIONS = ORDER[7:13]
LEAD, OTHER_ROUTES = ROUTES[0], ROUTES[1:]
P61, P58_P53 = ROUTES[:4], ROUTES[4:]
VARIANTS = ("prefix_plain", "cp_plain", "prefix_and_cp_plain", "wide_peaks", "physical_a5")
SHORT = {"prefix_plain": "前缀照搬", "cp_plain": "CP31 照搬", "prefix_and_cp_plain": "两者照搬",
         "wide_peaks": "峰放大", "physical_a5": "A5 窗放大"}
BRANCHES = ("L_LR", "L_FO", "U_FR", "U_FO", "B_A5_3")
FLAGGED = ROUTES + ("AP192", "D")
TABLES = ("table1_same_config", "table2_native_internal", "table2_mapping_variants", "branches", "products", "grids",
          "intervals_table1", "intervals_table2", "intervals_variants", "signal_distribution")
PLACEHOLDER = re.compile(r"\{\{(\w+)(?::(\w+))?\}\}")
NAME = {"VisA": "VisA", "MVTec": "MVTec AD"}  # the datasets as the report names them
RISK, CONCENTRATION = "share_risk_pkb", "share_concentrated"


def rows(folder, name):
    path = Path(folder) / f"{name}.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def pct(value, digits=2):
    return f"{100 * float(value):.{digits}f}"


def signed(value, digits=0):
    """A difference with its sign; what rounds to zero is written 0."""
    value = float(value)
    return "0" if round(value, digits) == 0 else ("{:+.%df}" % digits).format(value).replace("-", "−")


def span(low, high, scale=1, digits=0):
    return "[" + ", ".join(signed(float(v) * scale, digits) for v in (low, high)) + "]"


def dashed(text):
    return str(text).replace("-", "–")


def thousands(value):
    return f"{int(value):,}"


def lowhigh(values, digits=0):
    """The range of a list of numbers: the value itself, or low–high."""
    show = (lambda v: str(int(round(v)))) if digits == 0 else (lambda v: f"{v:.{digits}f}")
    low, high = show(min(values)), show(max(values))
    return low if low == high else dashed(f"{low}–{high}")


def list_of(names):
    return "、".join(sorted(set(names), key=ORDER.index)) or "无"


class Tables:
    def __init__(self, results, runs):
        self.t = {name: rows(results, name) for name in TABLES}
        for r in self.t["intervals_variants"]:
            r["config"] = f"{r['route']}@{r['variant']}"
        self.run = {name: rows(runs, name) for name in ("index", "gpu_windows", "jobs", "cost")}
        self.runs = Path(runs)
        self.first = {ds: {r["config"]: r for r in self.of("table1_same_config", ds)} for ds in DATASETS}
        self.second = {ds: {r["config"]: r for r in self.of("table2_native_internal", ds)} for ds in DATASETS}

    def of(self, table, ds):
        return [r for r in self.t[table] if r["dataset"] == ds]

    def value(self, ds, config, resolution, metric):
        """One reading of table 1; ``resolution`` is ``native`` or ``ref672``."""
        return self.first[ds][config][f"{resolution}_{metric}"]

    def side(self, table, ds, metric, configs=ORDER, **keys):
        """Of ``configs``, those whose paired interval for ``metric`` lies above 0, those below,
        and those without such a row. ``keys`` narrows the rows (a comparator, for instance)."""
        hit = {r["config"]: r for r in self.of(table, ds)
               if r["metric"] == metric and all(r[k] == v for k, v in keys.items())}
        above = [c for c in configs if c in hit and float(hit[c]["delta_low"]) > 0]
        below = [c for c in configs if c in hit and float(hit[c]["delta_high"]) < 0]
        return above, below, [c for c in configs if c not in hit]

    def variant_configs(self, variant):
        return [f"{route}@{variant}" for route in ROUTES]

    # ---- table 1: the same configuration at both resolutions
    def table1(self, ds):
        rows = sorted(self.of("table1_same_config", ds), key=lambda r: ORDER.index(r["config"]))
        iv = {(r["config"], r["metric"]): r for r in self.of("intervals_table1", ds)}

        def cell(config, metric, scale=1, digits=0):
            hit = iv.get((config, metric))
            return span(hit["delta_low"], hit["delta_high"], scale, digits) if hit else "—"

        first = rows[0]
        out = [f"{int(first['test_images']):,} 张测试图：微小 {first['micro_n']}、正常 {first['normal_n']}、异常 {int(first['positive_n']):,}；"
               f"{int(first['calibration_images']):,} 张校准图。原始分辨率下每图 {dashed(first['native_visual_rows'])} 个视觉行，"
               f"保留 {dashed(first['native_kept_rows'])} 行；672² 下 576 行，保留 192 行。", "",
               "| 配置 | 672² 微小 / 误报 / 异常 | 原始 微小 / 误报 / 异常 | Δ微小 [95%] | Δ误报 [95%] | Δ异常 [95%] |",
               "|---|---|---|---|---|---|"]
        for r in rows:
            name = r["config"]
            out.append(f"| {name} | {r['ref672_micro']} / {r['ref672_fp']} / {r['ref672_tp']} | "
                       f"{r['native_micro']} / {r['native_fp']} / {r['native_tp']} | "
                       f"{cell(name, 'micro')} | {cell(name, 'fp')} | {cell(name, 'tp')} |")
        out += ["", "| 配置 | 672² AUROC / AP (%) | 原始 AUROC / AP (%) | ΔAUROC 百分点 [95%] | ΔAP 百分点 [95%] |",
                "|---|---|---|---|---|"]
        for r in rows:
            name = r["config"]
            out.append(f"| {name} | {pct(r['ref672_auroc'])} / {pct(r['ref672_ap'])} | {pct(r['native_auroc'])} / {pct(r['native_ap'])} | "
                       f"{cell(name, 'auroc', 100, 2)} | {cell(name, 'ap', 100, 2)} |")
        return "\n".join(out)

    def transitions(self, ds):
        """Alarm changes behind the differences of table 1: what native adds, what it loses."""
        out = ["| 配置 | 微小检出：672² 漏、原始检出 | 672² 检出、原始漏 | 误报：原始新增 | 原始消失 | 异常检出：新增 | 消失 |",
               "|---|---|---|---|---|---|---|"]
        for r in sorted(self.of("table1_same_config", ds), key=lambda r: ORDER.index(r["config"])):
            out.append(f"| {r['config']} | +{r['micro_gain']} | −{r['micro_loss']} | +{r['normal_gain']} | −{r['normal_loss']} | "
                       f"+{r['positive_gain']} | −{r['positive_loss']} |")
        return "\n".join(out)

    def table1_moved(self, ds):
        out = []
        for metric, label in (("micro", "微小检出"), ("fp", "误报"), ("tp", "异常检出"), ("auroc", "AUROC"), ("ap", "AP")):
            up, down, _ = self.side("intervals_table1", ds, metric)
            more, less = ("多", "少") if metric in ("micro", "fp", "tp") else ("高", "低")
            out.append(f"- {label}：原始分辨率比 672² {more}、且区间不含 0 的有 {len(up)} 个（{list_of(up)}）；"
                       f"比 672² {less}、且区间不含 0 的有 {len(down)} 个（{list_of(down)}）。")
        return "\n".join(out)

    # ---- table 2: every configuration side by side at the native resolution
    def table2(self, ds):
        iv = {(r["config"], r["comparator"], r["metric"]): r for r in self.of("intervals_table2", ds)}

        def cell(config, comparator, metric):
            hit = iv.get((config, comparator, metric))
            return span(hit["delta_low"], hit["delta_high"]) if hit else "—"

        first = self.second[ds][ORDER[0]]
        out = [f"分母同表一：微小 {first['micro_n']}、正常 {first['normal_n']}、异常 {int(first['positive_n']):,}。", "",
               "| 配置 | 微小 | 误报 | 异常 | AUROC | AP | 对 AP192 Δ微小 [95%] | 对 AP192 Δ误报 [95%] | 对 D Δ微小 [95%] | 对 D Δ误报 [95%] |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for name in ORDER:
            r = self.second[ds][name]
            out.append(f"| {name} | {r['micro']} | {r['fp']} | {r['tp']} | {pct(r['auroc'])} | {pct(r['ap'])} | "
                       f"{cell(name, 'AP192', 'micro')} | {cell(name, 'AP192', 'fp')} | "
                       f"{cell(name, 'D', 'micro')} | {cell(name, 'D', 'fp')} |")
        return "\n".join(out)

    def table2_moved(self, ds):
        out = []
        for comparator in ("AP192", "D"):
            for metric, label in (("micro", "微小检出"), ("fp", "误报")):
                up, down, _ = self.side("intervals_table2", ds, metric, comparator=comparator)
                out.append(f"- 对 {comparator} 的{label}：区间整体在 0 以上的有 {len(up)} 个（{list_of(up)}），"
                           f"整体在 0 以下的有 {len(down)} 个（{list_of(down)}）。")
        return "\n".join(out)

    def leaders(self, ds):
        rows = self.of("table2_native_internal", ds)
        out = []
        for metric, label in (("micro", "微小检出"), ("fp", "误报"), ("tp", "异常检出"), ("auroc", "AUROC"), ("ap", "AP")):
            values = {r["config"]: float(r[metric]) for r in rows}
            shown = (lambda v: str(int(v))) if metric in ("micro", "fp", "tp") else (lambda v: pct(v) + "%")
            best = min(values.values()) if metric == "fp" else max(values.values())
            worst = max(values.values()) if metric == "fp" else min(values.values())
            pick = lambda value: "、".join(sorted((n for n, v in values.items() if v == value), key=ORDER.index))
            words = ("最少", "最多") if metric == "fp" else ("最多", "最少") if metric in ("micro", "tp") else ("最高", "最低")
            out.append(f"- {label}：{words[0]} {shown(best)}（{pick(best)}），{words[1]} {shown(worst)}（{pick(worst)}）。")
        return "\n".join(out)

    def ranking(self, ds):
        """The seventeen configurations by micro hits, then by false alarms, at both resolutions."""
        rows = sorted(self.of("table1_same_config", ds), key=lambda r: ORDER.index(r["config"]))
        out = []
        for resolution, label in (("ref672", "672²"), ("native", "原始分辨率")):
            order = sorted(rows, key=lambda r: (-int(r[f"{resolution}_micro"]), int(r[f"{resolution}_fp"]), ORDER.index(r["config"])))
            out.append(f"- {NAME[ds]}，{label}：" + " > ".join(f"{r['config']} {r[f'{resolution}_micro']}" for r in order) + "。")
        return "\n".join(out)

    def lead_table(self, ds):
        """The other six routes against the first-choice route, all at the native resolution."""
        iv = {(r["config"], r["metric"]): r for r in self.of("intervals_table2", ds) if r["comparator"] == LEAD}
        out = [f"| 路由 | 672² 微小 / 误报 | 原始 微小 / 误报 | 对 {LEAD} Δ微小 [95%] | Δ误报 [95%] | ΔAUROC 百分点 [95%] | ΔAP 百分点 [95%] |",
               "|---|---|---|---|---|---|---|"]
        for name in OTHER_ROUTES:
            r = self.first[ds][name]
            cells = [span(iv[(name, m)]["delta_low"], iv[(name, m)]["delta_high"], 100 if m in ("auroc", "ap") else 1,
                          2 if m in ("auroc", "ap") else 0) for m in ("micro", "fp", "auroc", "ap")]
            out.append(f"| {name} | {r['ref672_micro']} / {r['ref672_fp']} | {r['native_micro']} / {r['native_fp']} | "
                       + " | ".join(cells) + " |")
        return "\n".join(out)

    def lead_moved(self, ds):
        out = []
        for metric, label, more, less in (("micro", "微小检出", "多", "少"), ("fp", "误报", "多", "少"),
                                          ("auroc", "AUROC", "高", "低"), ("ap", "AP", "高", "低")):
            up, down, _ = self.side("intervals_table2", ds, metric, configs=OTHER_ROUTES, comparator=LEAD)
            out.append(f"- {NAME[ds]}，{label}：比 {LEAD} {more}且区间不含 0 的有 {len(up)} 个（{list_of(up)}）；"
                       f"{less}且区间不含 0 的有 {len(down)} 个（{list_of(down)}）。")
        return "\n".join(out)

    # ---- the other ways of carrying the quantities
    def variants(self, ds):
        iv = {(r["route"], r["variant"], r["metric"]): r for r in self.of("intervals_variants", ds)}
        out = ["| 路由 | 搬法 | 微小 | 误报 | AUROC | AP | 与默认之差 微小 [95%] | 误报 [95%] | AUROC 百分点 [95%] | AP 百分点 [95%] |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for route in ROUTES:
            b = self.second[ds][route]
            out.append(f"| {route} | 默认 | {b['micro']} | {b['fp']} | {pct(b['auroc'])} | {pct(b['ap'])} | — | — | — | — |")
            for r in [r for r in self.of("table2_mapping_variants", ds) if r["route"] == route]:
                cell = lambda metric, scale=1, digits=0: span(
                    iv[route, r["variant"], metric]["delta_low"], iv[route, r["variant"], metric]["delta_high"], scale, digits)
                out.append(f"| | {SHORT[r['variant']]} | {r['micro']} | {r['fp']} | {pct(r['auroc'])} | {pct(r['ap'])} | "
                           f"{signed(int(r['micro']) - int(b['micro']))} {cell('micro')} | "
                           f"{signed(int(r['fp']) - int(b['fp']))} {cell('fp')} | {cell('auroc', 100, 2)} | {cell('ap', 100, 2)} |")
        return "\n".join(out)

    def variants_best(self, ds):
        """For each route, the variant with the most micro hits and the one with the fewest false alarms."""
        out = []
        for route in ROUTES:
            mine = [r for r in self.of("table2_mapping_variants", ds) if r["route"] == route]
            base = [r for r in self.of("table2_native_internal", ds) if r["config"] == route][0]
            allv = [dict(base, variant="default")] + mine
            most = max(int(r["micro"]) for r in allv)
            fewest = min(int(r["fp"]) for r in allv)
            name = lambda r: "默认" if r["variant"] == "default" else SHORT[r["variant"]]
            out.append(f"- {route}：微小检出最多 {most}（{'、'.join(name(r) for r in allv if int(r['micro']) == most)}），"
                       f"误报最少 {fewest}（{'、'.join(name(r) for r in allv if int(r['fp']) == fewest)}）。")
        return "\n".join(out)

    def variants_moved(self, ds):
        """Per variant: for how many routes its difference from the default leaves 0 out."""
        out = []
        for variant in VARIANTS:
            parts = []
            for metric, label, more, less in (("micro", "微小检出", "多", "少"), ("fp", "误报", "多", "少"),
                                              ("auroc", "AUROC", "高", "低"), ("ap", "AP", "高", "低")):
                up, down, _ = self.side("intervals_variants", ds, metric, configs=self.variant_configs(variant))
                parts.append(f"{label} {more} {len(up)}、{less} {len(down)}")
            out.append(f"- {SHORT[variant]}：7 条路由里区间不含 0 的条数：" + "；".join(parts) + "。")
        return "\n".join(out)

    # ---- how many images every branch took
    def allocation(self, ds, resolution):
        return {(r["route"], r["branch"]): r for r in self.of("branches", ds)
                if r["variant"] == "default" and r["resolution"] == resolution}

    def branches(self, ds):
        mine = self.allocation(ds, "native")
        out = ["| 路由 | 分支 | 测试图 微小 / 正常 / 异常 | 微小检出 | 误报 | 异常检出 | 校准图 |", "|---|---|---|---|---|---|---|"]
        for route in ROUTES:
            total = dict(test=0, micro=0, fp=0, tp=0, cal=0)
            for branch in BRANCHES:
                r = mine.get((route, branch))
                if not r or int(r["test_images"]) == 0:
                    continue
                total["test"] += int(r["test_images"])
                total["cal"] += int(r["calibration_images"])
                for key in ("micro", "fp", "tp"):
                    total[key] += int(r[key])
                out.append(f"| {route} | {branch} | {r['micro_n']} / {r['normal_n']} / {r['positive_n']} | {r['micro']} | "
                           f"{r['fp']} | {r['tp']} | {thousands(r['calibration_images'])} |")
            out.append(f"| | 合计 | {thousands(total['test'])} 张 | {total['micro']} | {total['fp']} | {total['tp']} | {thousands(total['cal'])} |")
        return "\n".join(out)

    def branches_moved(self, ds):
        """The same allocation at both resolutions: where the carried gates cut now."""
        now, was = self.allocation(ds, "native"), self.allocation(ds, "ref672")
        out = ["| 路由 | 分支 | 测试图 672² | 原始 | 校准图 672² | 原始 |", "|---|---|---:|---:|---:|---:|"]
        for route in ROUTES:
            for branch in BRANCHES:
                if (route, branch) in now:
                    out.append(f"| {route} | {branch} | {was[route, branch]['test_images']} | {now[route, branch]['test_images']} | "
                               f"{thousands(was[route, branch]['calibration_images'])} | {thousands(now[route, branch]['calibration_images'])} |")
        return "\n".join(out)

    # ---- per product
    def products(self, ds, config):
        out = ["| 产品 | 视觉行 / 保留 | 测试图 微小 / 正常 / 异常 | 原始 微小 / 误报 / 异常 | 672² 微小 / 误报 / 异常 | Δ微小 / Δ误报 | AUROC 原始 / 672² | AP 原始 / 672² |",
               "|---|---|---|---|---|---|---|---|"]
        for r in [r for r in self.of("products", ds) if r["config"] == config]:
            out.append(f"| {r['product']} | {r['visual_rows']} / {r['kept_rows']} | {r['micro_n']} / {r['normal_n']} / {r['positive_n']} | "
                       f"{r['micro']} / {r['fp']} / {r['tp']} | {r['ref672_micro']} / {r['ref672_fp']} / {r['ref672_tp']} | "
                       f"{signed(int(r['micro']) - int(r['ref672_micro']))} / {signed(int(r['fp']) - int(r['ref672_fp']))} | "
                       f"{pct(r['auroc'])} / {pct(r['ref672_auroc'])} | {pct(r['ap'])} / {pct(r['ref672_ap'])} |")
        return "\n".join(out)

    def products_lead(self, ds):
        return self.products(ds, LEAD)

    def products_ap192(self, ds):
        return self.products(ds, "AP192")

    def products_d(self, ds):
        return self.products(ds, "D")

    def flagged(self, ds, resolution="native"):
        """(configuration, product, why) by three fixed rules: no micro hit although the product
        has at least ten micro defects; false alarms on at least a tenth of the normals; AUROC
        under 60%."""
        out = []
        for config in FLAGGED:
            for r in [r for r in self.of("products", ds) if r["config"] == config]:
                read = (lambda metric: r[metric]) if resolution == "native" else (lambda metric: r[f"ref672_{metric}"])
                why = []
                if int(read("micro")) == 0 and int(r["micro_n"]) >= 10:
                    why.append(f"微小 0/{r['micro_n']}")
                if int(r["normal_n"]) >= 20 and int(read("fp")) >= 0.10 * int(r["normal_n"]):
                    why.append(f"误报 {read('fp')}/{r['normal_n']}")
                if float(read("auroc")) < 0.60:
                    why.append(f"AUROC {pct(read('auroc'))}%")
                if why:
                    out.append((config, r["product"], "，".join(why)))
        return out

    def flags672(self, ds):
        return self.flags(ds, "ref672")

    def flags(self, ds, resolution="native"):
        mine = self.flagged(ds, resolution)
        out = []
        for config in FLAGGED:
            notes = [f"{product}（{why}）" for c, product, why in mine if c == config]
            if notes:
                out.append(f"- {config}：" + "；".join(notes))
        return "\n".join(out) or "- 按这三条规则没有产品被标出。"

    def flags_moved(self, ds):
        now = {(c, p) for c, p, _ in self.flagged(ds, "native")}
        was = {(c, p) for c, p, _ in self.flagged(ds, "ref672")}
        order = lambda pairs: sorted(pairs, key=lambda t: (ORDER.index(t[0]), t[1]))
        new, gone = order(now - was), order(was - now)
        out = [f"- **{NAME[ds]}。** 三条规则在原始分辨率下标出 {len(now)} 个“配置、产品”组合，672² 下标出 {len(was)} 个。"]
        if new:
            out.append(f"- 原始分辨率下新标出的 {len(new)} 个：" + "、".join(f"{c} 的 {p}" for c, p in new) + "。")
        if gone:
            out.append(f"- 672² 下标出、原始分辨率下不再标出的 {len(gone)} 个：" + "、".join(f"{c} 的 {p}" for c, p in gone) + "。")
        return "\n".join(out)

    # ---- where the carried gates fall
    def signals(self, ds, cohort="cal"):
        """Per product: the share of images above the risk and concentration gates at both
        resolutions. A gate carried unchanged cuts a different share when the signal moves."""
        rows = [r for r in self.of("signal_distribution", ds) if r["cohort"] == cohort and r["product"] != POOL]
        was = {r["product"]: r for r in rows if r["resolution"] == "ref672"}
        out = ["| 产品 | 图 | 风险 PKB0131 ≥ 1.255 | 集中度 CP31 ≥ u |", "|---|---:|---|---|"]
        for r in [r for r in rows if r["resolution"] == "native"]:
            w = was.get(r["product"])
            if not w:
                continue
            share = lambda key: f"{100 * float(w[key]):.1f}% → {100 * float(r[key]):.1f}%"
            out.append(f"| {r['product']} | {r['images']} | {share(RISK)} | {share(CONCENTRATION)} |")
        return "\n".join(out)

    def pooled(self, ds, cohort, resolution, key):
        hit = [r for r in self.of("signal_distribution", ds)
               if r["cohort"] == cohort and r["product"] == POOL and r["resolution"] == resolution]
        return 100 * float(hit[0][key]) if hit else float("nan")

    def signal_moved(self, ds, key):
        """(product, share at 672², share now) by the size of the change, largest first."""
        rows = [r for r in self.of("signal_distribution", ds) if r["cohort"] == "cal" and r["product"] != POOL]
        was = {r["product"]: r for r in rows if r["resolution"] == "ref672"}
        now = [(r["product"], 100 * float(was[r["product"]][key]), 100 * float(r[key]))
               for r in rows if r["resolution"] == "native" and r["product"] in was]
        return sorted(now, key=lambda t: -abs(t[2] - t[1]))

    def cleanup(self):
        path = self.runs / "cleanup.json"
        if not path.exists():
            return "运行目录还在，尚未删除。"
        note = json.loads(path.read_text())
        rows = [f"| {name} | {entry['gib']:.2f} | {entry['files']:,} |" for name, entry in note["by_folder"].items()]
        return "\n".join([
            f"{note['deleted_at']}（本机时间），{note['host']}，按计划把整个运行目录 `{note['path']}` 删除，"
            f"共 {note['bytes'] / 1e9:.2f} GB、{note['files']:,} 个文件。",
            "",
            "删除前核对过四件事：`runs/checks.csv` 里的检查全部通过；两张表、区间、逐图分数和阈值已在 `results/`；"
            "`python -m e007.report --verify` 没有找不到出处的数字；两条 Run 记录已登记。删除由 `python -m e007.cleanup --delete` 执行，"
            "这四件事有任何一件不成立它就拒绝删除。",
            "",
            "| 目录 | GB | 文件数 |",
            "|---|---:|---:|",
            *rows,
            "",
            f"删除后 `/home` 的可用空间从 {note['home_free_gib_before']:,} GiB 升到 {note['home_free_gib_after']:,} GiB。"
            "机器可读的记录在 `runs/cleanup.json`。",
            *(["实验目录里另有一处早先空跑留下的草稿（`" + "、".join(note["also_removed"]) + "`），不是交付物，一并删除。"]
              if note.get("also_removed") else []),
            "",
            "仓库里留下的是 `results/`、`runs/`、`configs/`、`e007/` 和 `tests/`。原始日志、逐图记录的原件、选格顺序和正常库随运行目录一起删除，"
            "它们的位置和哈希留在 `runs/index.csv` 里。",
        ])

    # ---- resolution, cost and resources
    def grids(self, ds):
        mine = self.of("grids", ds)
        width = [int(r["original_width"]) for r in mine]
        height = [int(r["original_height"]) for r in mine]
        rows = [int(r["visual_rows"]) for r in mine]
        kept = [int(r["kept_rows"]) for r in mine]
        span = lambda values: str(min(values)) if min(values) == max(values) else dashed(f"{min(values)}–{max(values)}")
        return (f"{len(mine)} 个产品，原图宽 {min(width)}–{max(width)}、高 {min(height)}–{max(height)} 像素；"
                f"对齐后每图 {span(rows)} 个视觉行，保留 {span(kept)} 行。")

    def cost(self):
        out = ["| 库 | 队列 | 图 | 视觉塔 | 特征 | 选格 | 读出合计 | 全流程 | 视觉行 | 保留行 |", "|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
        for c in self.run["cost"]:
            readout = sum(float(c[f"readout_{arm}"]) for arm in ARMS)
            out.append(f"| {NAME[c['dataset']]} | {c['cohort']} | {thousands(c['images'])} | {float(c['vision_mean']):.2f} | "
                       f"{float(c['features_total_mean']):.2f} | {float(c['select_mean']):.2f} | {readout:.2f} | "
                       f"{float(c['total_mean']):.2f} | {c['visual_rows']} | {c['kept_rows']} |")
        return "\n".join(out)

    def count(self, kind):
        return str({"configs": len(ORDER), "routes": len(ROUTES), "arms": len(ACTIONS)}[kind])

    def resource(self, key):
        win, jobs, index = self.run["gpu_windows"], self.run["jobs"], self.run["index"]
        images = sum(int(r["images"]) for r in index if r["phase"] != "bank" and r["state"] == "done")
        if not win:  # no worker has exited yet
            return f"{images:,}" if key == "images" else "—"
        hours = sum(float(w["hours"]) for w in win)
        by_kind = {}
        for j in jobs:
            by_kind[j["kind"]] = by_kind.get(j["kind"], 0.0) + float(j["hours"])
        begin = min(float(w["start_epoch"]) for w in win)
        end = max(float(w["end_epoch"]) for w in win)
        first = min([begin] + [float(j["start_epoch"]) for j in jobs])
        cards = {w["gpu"] for w in win}
        values = dict(windows=str(len(win)), gpu_hours=f"{hours:.2f}", gpu_hours3=f"{hours:.3f}",
                      total_hours3=f"{hours + sum(by_kind.values()):.3f}",
                      prep_hours3=f"{sum(h for kind, h in by_kind.items() if kind != 'attention_diag'):.3f}",
                      diag_hours3=f"{by_kind.get('attention_diag', 0.0):.3f}",
                      job_hours=f"{sum(by_kind.values()):.2f}",
                      prep_hours=f"{sum(h for kind, h in by_kind.items() if kind != 'attention_diag'):.2f}",
                      diag_hours=f"{by_kind.get('attention_diag', 0.0):.2f}",
                      total_hours=f"{hours + sum(by_kind.values()):.2f}", wall=f"{(end - begin) / 3600:.2f}",
                      full_wall=f"{(end - first) / 3600:.2f}",
                      hours_per_card=f"{hours / max(len(cards), 1):.2f}", cards=str(len(cards)),
                      shards=f"{sum(1 for r in index if r['phase'] != 'bank'):,}",
                      banks=str(sum(1 for r in index if r['phase'] == 'bank')),
                      images=f"{images:,}", answers=f"{images * 10:,}", peak=f"{max(float(w['peak_allocated_gib']) for w in win):.2f}",
                      retried=str(sum(1 for r in index if r["retried"] == "1" or int(r["attempt"]) > 1)),
                      unfinished=str(sum(1 for r in index if r["state"] != "done")))
        plan = EXP / "configs/native_run.json"
        values["shard"] = str(json.loads(plan.read_text())["shard_size"]) if plan.exists() else "—"
        return values[key]

    def parity(self):
        """The 672 x 672 parity reports: the untouched library path against E006, and the
        grouped-window attention that was tried and dropped."""
        path = self.runs / "parity672.json"
        if not path.exists():
            return "—"
        report = json.loads(path.read_text())
        lib = report["library_path"][-1]
        orders = sum(p["order_equal"] for p in lib["products"])
        text = (f"未改动的库路径：{len(lib['products'])} 个产品各 {lib['products'][0]['images']} 张图，{lib['checks']} 项检查全部与 E006 归档一致"
                f"（{orders} 条选格顺序逐位相同，四个 X 动作的读数差为 {max(p['score_maxdiff'] for p in lib['products']):.1f}）。")
        grouped = report.get("grouped_window_attention")
        if grouped:
            diffs = [v for p in grouped["products"] for v in p["map_maxdiff"]]
            text += (f"为了省显存，曾把视觉塔注意力按窗口分组、改用 flash 内核：在另外 {sum(p['images'] for p in grouped['products'])} 张 672² 图上，"
                     f"特征图无一相同（最大差 {min(diffs):.2f}–{max(diffs):.2f}），{grouped['mismatches']} 次选格顺序比较（9 个动作）无一相同，"
                     f"读数最大相差 {max(p['score_maxdiff'] for p in grouped['products']):.2f}，所以弃用。")
        return text

    def chunked(self):
        """The library call against the same math kernel applied in query chunks, at both sizes."""
        path = self.runs / "attention_variants.json"
        if not path.exists():
            return "—"
        report = json.loads(path.read_text())
        rows = [(image, size) for image in report["images"] for size in image["sizes"]]
        chunks = lambda size: [c for c in size["comparisons"] if c["between"][0] == "library" and c["between"][1].startswith("chunk")]
        at = lambda name: [size for _, size in rows if size["size"] == name]
        forced = [c for _, size in rows for c in size["comparisons"] if c["between"][1] == "math"]
        small = [c for size in at("672") for c in chunks(size)]
        large = [c for size in at("native") for c in chunks(size)]
        assert all(c["equal"] for c in forced) and all(c["equal"] for c in small) and not any(c["equal"] for c in large)
        peak = lambda sizes, name: [float(size["runs"][name]["peak_allocated_gib"]) for size in sizes]
        cut = [value for chunk in report["chunks"] for value in peak(at("native"), f"chunk{chunk}")]
        return (f"正式运行结束后另做了一次单卡诊断（`python -m e007.attention_diag`，{len(report['images'])} 张校准图，每张各看 672² 和原始分辨率）。"
                f"显式指定数学内核，与库路径逐位相同。把同一个数学内核按查询分块调用（每块 {'、'.join(str(c) for c in report['chunks'])} 行）："
                f"672² 下（每图 {lowhigh([size['visual_rows'] for size in at('672')])} 行）三种分块都与库路径逐位相同；"
                f"原始分辨率下（每图 {lowhigh([size['visual_rows'] for size in at('native')])} 行）三种分块的输出都与库路径不同，"
                f"{lowhigh([100 * c['share_different'] for c in large], 0)}% 的数值不同，最大绝对差 {lowhigh([c['max_abs'] for c in large], 2)}，"
                f"而输出本身的平均绝对值只有 {lowhigh([c['mean_abs_reference'] for c in large], 2)}。"
                f"分块确实省显存：这几张图的视觉塔峰值显存从 {lowhigh(peak(at('native'), 'library'), 2)} GiB 降到 {lowhigh(cut, 2)} GiB。"
                "记录在 `runs/attention_variants.json`。")

    def checks(self):
        """How many closeout checks passed, and which did not."""
        path = self.runs / "checks.csv"
        if not path.exists():
            return "—"
        with path.open(newline="", encoding="utf-8") as fp:
            mine = list(csv.DictReader(fp))
        failed = [r for r in mine if r["status"] == "FAIL"]
        info = [r for r in mine if r["status"] == "info"]
        note = f"{len(mine)} 项检查，{len(mine) - len(failed) - len(info)} 项通过"
        if info:
            note += "，" + "、".join(f"“{r['check']}”只是记录（{r['detail']}）" for r in info)
        if failed:
            note += "；未通过：" + "；".join(f"{r['check']}（{r['detail']}）" for r in failed)
        return note + "。"

    def estimate(self):
        """What the small-scale measurement predicted for the whole run, next to what it took."""
        with (self.runs / "pilot.csv").open(newline="", encoding="utf-8") as fp:
            pilots = list(csv.DictReader(fp))
        if not pilots or not self.run["gpu_windows"]:
            return "—"
        latest = max(p["log"] for p in pilots)
        planned, parts = 0.0, []
        for ds in DATASETS:
            mine = [p for p in pilots if p["log"] == latest and p["dataset"] == ds]
            rows = [r for r in self.run["index"] if r["dataset"] == ds]
            if not mine:
                continue
            want = sum(int(r["images"]) for r in rows if r["phase"] != "bank" and r["state"] == "done")
            banks = sum(1 for r in rows if r["phase"] == "bank")
            seconds = want * sum(float(p["seconds_per_image"]) for p in mine) / len(mine) + banks * sum(
                float(p["bank_seconds"]) for p in mine) / len(mine)
            planned += seconds
            parts.append(f"{ds} 小试 {sum(float(p['seconds_per_image']) for p in mine) / len(mine):.2f} 秒/图")
        hours = sum(float(w["hours"]) for w in self.run["gpu_windows"])
        wall = (max(float(w["end_epoch"]) for w in self.run["gpu_windows"])
                - min(float(w["start_epoch"]) for w in self.run["gpu_windows"])) / 3600
        return (f"最后一次小试（{'，'.join(parts)}）折算全量为 {planned / 3600:.2f} GPU 小时、8 张卡约 {planned / 3600 / 8:.2f} 小时；"
                f"实际 {hours:.2f} GPU 小时、挂钟 {wall:.2f} 小时。")

    def early_test(self):
        """Test shards that were taken before the calibration gate started."""
        path = self.runs / "calibration_gate.json"
        if not path.exists():
            return "—"
        started = json.loads(path.read_text()).get("gate_started")
        if not started:
            return "—"
        early = [r for r in self.run["index"] if r["phase"] == "test" and r["start"] < started]
        return "、".join(f"{r['product']} 的 {r['images']} 张（GPU {r['gpu']}，{r['start'][11:16]} 起跑）" for r in early) or "没有"

    def gate_summary(self):
        """The calibration checks as they happened, including the alarm whose premise was wrong."""
        path = self.runs / "calibration_gate.json"
        if not path.exists():
            return "—"
        gate = json.loads(path.read_text())
        calibration = gate.get("calibration") or {}
        if not calibration:
            return "—"
        alarms = max(max(entry["alarms"]) for entry in calibration.values())
        allowed = [entry["allowed_calibration_alarms"] for entry in calibration.values()]
        text = (f"{len(calibration)} 个产品，图数、有限值、单库单网格和阈值报警数都通过：单个产品单个配置的校准报警最多 {alarms} 张，"
                f"规则允许的上限按产品为 {min(allowed)}–{max(allowed)} 张（n // 20）。")
        first = gate.get("first_check") or {}
        if first.get("problems"):
            rows = [r for r in self.t["signal_distribution"] if r["cohort"] == "cal" and r["product"] != POOL]
            was = max(float(r["full_input_yes_rate"]) for r in rows if r["resolution"] == "ref672")
            now = max(float(r["full_input_yes_rate"]) for r in rows if r["resolution"] == "native")
            text += (f" 首次检查另把 {first['products_flagged']} 个产品都标为“全量输入在多数正常图上答 Yes”，所以没有放行。"
                     f"查数据后发现是这条检查的前提写反了：全量输入在正常校准图上答 Yes 的比例本来就很低，"
                     f"672² 下各产品最高 {100 * was:.1f}%，原始分辨率下最高 {100 * now:.1f}%。"
                     "执行者据此手工放行，把检查改成“多数正常图答 Yes 才报警”，复核通过。首次记录、放行理由和复核都在 "
                     "`runs/calibration_gate.json`。")
        return text

    def gate_started(self):
        """When the gate began to hold the test shards."""
        path = self.runs / "calibration_gate.json"
        started = json.loads(path.read_text()).get("gate_started") if path.exists() else None
        return started[11:16] if started else "（时间没有记录）"

    def gate_gap(self):
        """How long no shard ran between the last calibration shard and the first test shard
        after the gate: its crash, its refused check and the hand-made release."""
        path = self.runs / "calibration_gate.json"
        if not path.exists():
            return "—"
        index = self.run["index"]
        cal_end = max(r["end"] for r in index if r["phase"] == "cal")
        starts = [r["start"] for r in index if r["phase"] == "test" and r["start"] > cal_end]
        if not starts:
            return "—"
        assert not [r for r in index if r["start"] < cal_end < r["end"]], "a shard ran while the gate held"
        seconds = int(time.mktime(time.strptime(min(starts), "%Y-%m-%d %H:%M:%S"))
                      - time.mktime(time.strptime(cal_end, "%Y-%m-%d %H:%M:%S")))
        return f"从最后一个校准分片完成到放行后的第一个测试分片起跑，显卡上没有任务，共 {seconds} 秒。"

    # ---- prose: every figure is read off the tables here, and what a sentence takes for
    # granted is asserted before the sentence is written
    def summary(self):
        A, B = (NAME[ds] for ds in DATASETS)
        every, routes = set(ORDER), set(ROUTES)
        above = lambda table, ds, metric, **keys: set(self.side(table, ds, metric, **keys)[0])
        below = lambda table, ds, metric, **keys: set(self.side(table, ds, metric, **keys)[1])
        count = lambda ds, config, resolution, metric: int(self.value(ds, config, resolution, metric))
        share = lambda ds, config, resolution, metric: float(self.value(ds, config, resolution, metric))
        both = lambda ds, configs, resolution, metric: lowhigh([count(ds, c, resolution, metric) for c in configs])
        now = lambda ds, configs, metric: lowhigh([int(self.second[ds][c][metric]) for c in configs])
        gap = lambda ds, metric: lowhigh([int(r[f"delta_{metric}"]) for r in self.first[ds].values()])
        total = lambda ds, config: int(self.second[ds][config]["micro"])
        a, b = DATASETS
        all_variants = [c for v in VARIANTS for c in self.variant_configs(v)]
        rows = {ds: lowhigh([int(r["visual_rows"]) for r in self.of("grids", ds)]) for ds in DATASETS}
        kept = {ds: lowhigh([int(r["kept_rows"]) for r in self.of("grids", ds)]) for ds in DATASETS}

        # table 1: what the sentences rely on
        assert above("intervals_table1", a, "auroc") == every and above("intervals_table1", a, "ap") == every
        assert not below("intervals_table1", a, "auroc") and not below("intervals_table1", a, "ap")
        assert min(int(r["delta_micro"]) for r in self.first[a].values()) > 0
        assert not above("intervals_table1", a, "micro") & routes and not below("intervals_table1", a, "micro")
        assert not above("intervals_table1", a, "fp") and not below("intervals_table1", a, "fp")
        for metric in ("auroc", "ap", "micro", "tp"):
            assert not above("intervals_table1", b, metric) and not below("intervals_table1", b, metric)
        assert not below("intervals_table1", b, "fp") and above("intervals_table1", b, "fp") == routes
        assert both(b, ROUTES, "ref672", "fp") == "7"
        lower = {m: sum(share(b, c, "native", m) < share(b, c, "ref672", m) for c in ORDER) for m in ("auroc", "ap")}
        table1 = (f"**表一：同一配置从 672² 搬到原始分辨率。** {A} 上 17 个配置的 AUROC 和 AP 都升高，区间都不含 0"
                  f"（首选路由 {LEAD}：AUROC {pct(share(a, LEAD, 'ref672', 'auroc'))}% → {pct(share(a, LEAD, 'native', 'auroc'))}%，"
                  f"AP {pct(share(a, LEAD, 'ref672', 'ap'))}% → {pct(share(a, LEAD, 'native', 'ap'))}%）；"
                  f"微小检出每个配置都多了 {gap(a, 'micro')} 张，其中 {len(above('intervals_table1', a, 'micro'))} 个的区间不含 0，"
                  f"7 条路由的都含 0；误报的变化区间都含 0。"
                  f"{B} 上 AUROC 有 {lower['auroc']} 个配置低、{len(ORDER) - lower['auroc']} 个高，AP 有 {lower['ap']} 个低、"
                  f"{len(ORDER) - lower['ap']} 个高，区间都含 0；7 条路由的误报从 {both(b, ROUTES, 'ref672', 'fp')} 张升到 "
                  f"{both(b, ROUTES, 'native', 'fp')} 张，区间都不含 0，其余 {len(ORDER) - len(ROUTES)} 个配置的误报变化区间都含 0。")

        # table 2
        for ds in DATASETS:
            assert above("intervals_table2", ds, "micro", comparator="AP192") == routes
        assert above("intervals_table2", a, "micro", comparator="D") == routes
        assert not above("intervals_table2", b, "micro", comparator="D") and not below("intervals_table2", b, "micro", comparator="D")
        assert all(count(b, c, "ref672", "micro") == count(b, LEAD, "ref672", "micro") for c in ROUTES)
        most = max(int(self.second[b][c]["fp"]) for c in ORDER)
        top = [c for c in ORDER if int(self.second[b][c]["fp"]) == most]
        assert set(top) <= routes
        table2 = (f"**表二：原始分辨率下互比。** {A} 上 7 条路由的微小检出 {now(a, ROUTES, 'micro')}，比固定压缩 AP192"
                  f"（{total(a, 'AP192')}）和全量输入 D（{total(a, 'D')}）多，区间都不含 0。"
                  f"{B} 上路由的微小检出 {now(b, ROUTES, 'micro')}，比 AP192（{total(b, 'AP192')}）多且区间不含 0，"
                  f"和 D（{total(b, 'D')}）的差值区间都含 0；路由的误报是 {now(b, ROUTES, 'fp')} 张，"
                  f"17 个配置里最多的 {most} 张就在路由里（{list_of(top)}）。")

        # the routes among themselves
        for ds in DATASETS:
            for metric in ("micro", "fp", "auroc", "ap"):
                up, down, _ = self.side("intervals_table2", ds, metric, configs=OTHER_ROUTES, comparator=LEAD)
                assert not up and not down, (ds, metric)
        assert all(count(b, c, "ref672", "fp") == count(b, LEAD, "ref672", "fp") for c in ROUTES)
        among = (f"**路由之间。** 672² 下 7 条路由的读数挤在一起：{A} 上微小检出 {both(a, ROUTES, 'ref672', 'micro')}、误报 "
                 f"{both(a, ROUTES, 'ref672', 'fp')}；{B} 上都是 {count(b, LEAD, 'ref672', 'micro')} / {count(b, LEAD, 'ref672', 'fp')}。"
                 f"原始分辨率下 {A} 上 P58、P53 的三个点读到 {now(a, P58_P53, 'micro')}，P61 的四个点是 {now(a, P61, 'micro')}；"
                 f"{B} 上两组的误报分别是 {now(b, P58_P53, 'fp')} 和 {now(b, P61, 'fp')}。"
                 f"这 6 条路由对 {LEAD} 的微小检出、误报、AUROC 和 AP 之差，配对区间都含 0。")

        # the other ways of carrying the quantities
        window = [r for r in self.of("table2_mapping_variants", a) if r["variant"] == "physical_a5"]
        assert all(int(r["micro"]) > int(self.second[a][r["route"]]["micro"]) for r in window)
        assert all(int(r["fp"]) < int(self.second[a][r["route"]]["fp"]) for r in window)
        plain = self.variant_configs("cp_plain")
        assert below("intervals_variants", a, "auroc", configs=plain) == set(plain)
        assert below("intervals_variants", a, "ap", configs=plain) == set(plain)
        for ds in DATASETS:
            for metric in ("micro", "fp"):
                assert not above("intervals_variants", ds, metric, configs=all_variants)
                assert not below("intervals_variants", ds, metric, configs=all_variants)
        variant = (f"**另一种搬法。** 只靠回放就能得到的 5 种变体都算了。{A} 上把背景支的 A5 窗按物理范围放大（`physical_a5`），"
                   f"7 条路由都是微小检出变多、误报变少，但配对区间都含 0；把 CP31 的 48 和 192 照搬（`cp_plain`），"
                   f"7 条路由的 AUROC 和 AP 都变低，区间不含 0。{B} 上所有变体与默认的微小检出、误报之差，区间都含 0。")

        cost = (f"**成本。** 共 {self.resource('total_hours')} GPU 小时，其中正式运行 {self.resource('gpu_hours')}；"
                f"正式运行挂钟 {self.resource('wall')} 小时，从第一次小试到跑完 {self.resource('full_wall')} 小时。"
                + ("运行目录已按计划删除，留下的是 `results/` 里的表、逐图分数和阈值。"
                   if (self.runs / "cleanup.json").exists() else "运行目录还在，核对完后删除。"))
        return "\n".join([
            f"- **跑了什么。** 原始分辨率没有降档，预算按压缩比走：每图保留 round(N/3) 行（{A} 每图 {rows[a]} 行、保留 {kept[a]} 行；"
            f"{B} 每图 {rows[b]} 行、保留 {kept[b]} 行）。默认清单 17 个配置在两个库上都有结果；没有调参，没有按测试结果改任何东西。",
            "- " + table1, "- " + table2, "- " + among, "- " + variant, "- " + cost])

    def observations(self):
        A, B = (NAME[ds] for ds in DATASETS)
        a, b = DATASETS
        routes = set(ROUTES)
        count = lambda ds, config, resolution, metric: int(self.value(ds, config, resolution, metric))
        both = lambda ds, configs, resolution, metric: lowhigh([count(ds, c, resolution, metric) for c in configs])
        now = lambda ds, configs, metric: lowhigh([int(self.second[ds][c][metric]) for c in configs])
        sides = lambda table, ds, metric, **keys: self.side(table, ds, metric, **keys)[:2]
        out = []

        # ---- the routes among themselves
        rest = [c for c in ROUTES if c != LEAD]
        assert all(count(b, c, "ref672", "micro") == count(b, LEAD, "ref672", "micro") for c in ROUTES)
        assert all(count(b, c, "ref672", "fp") == count(b, LEAD, "ref672", "fp") for c in ROUTES)
        if count(a, LEAD, "ref672", "micro") == max(count(a, c, "ref672", "micro") for c in ROUTES):
            first = (f"- **{A}。** 672² 下 {LEAD} 是 7 条路由里微小检出最多的，也不过比其余六条多 "
                     f"{lowhigh([count(a, LEAD, 'ref672', 'micro') - count(a, c, 'ref672', 'micro') for c in rest])} 张；"
                     f"P61 的四个点和 P58、P53 的三个点之间最多相差 "
                     f"{max(abs(count(a, c, 'ref672', 'micro') - count(a, d, 'ref672', 'micro')) for c in P61 for d in P58_P53)} 张。")
        else:
            first = ""
        close = sorted(count(a, c, "native", "micro") - count(a, d, "native", "micro") for c in P58_P53 for d in P61)
        rank = 1 + sum(count(a, c, "native", "micro") > count(a, LEAD, "native", "micro") for c in ROUTES)
        out += ["### 672² 下并列的路由，到了原始分辨率", "",
                first + f"原始分辨率下后者比前者多 {close[0]}–{close[-1]} 张微小检出；{LEAD} 的 {count(a, LEAD, 'native', 'micro')} "
                f"按微小检出在 7 条路由里排第 {rank}。",
                f"- **{B}。** 672² 下 7 条路由的读数完全相同（{count(b, LEAD, 'ref672', 'micro')} / {count(b, LEAD, 'ref672', 'fp')}）。"
                f"原始分辨率下 P61 的四个点微小检出 {now(b, P61, 'micro')}、误报 {now(b, P61, 'fp')}；"
                f"P58、P53 的三个点微小检出 {now(b, P58_P53, 'micro')}、误报 {now(b, P58_P53, 'fp')}。"]
        resampled = [float(r["share_up"]) for r in self.of("intervals_table2", a)
                     if r["comparator"] == LEAD and r["metric"] == "micro" and r["config"] in P58_P53]
        out.append(f"- **有没有分出高下。** 6 条路由对 {LEAD} 的差做了配对重抽（第 4 节的表）：两个库上，微小检出、误报、AUROC、AP 的区间都含 0。"
                   f"{A} 上 P58、P53 三条路由的微小检出，在 {lowhigh([100 * s for s in resampled], 0)}% 的重抽里比 {LEAD} 多。")
        for ds in DATASETS:
            for metric in ("micro", "fp", "auroc", "ap"):
                assert not any(sides("intervals_table2", ds, metric, configs=OTHER_ROUTES, comparator=LEAD)), (ds, metric)
        was, now_ = self.allocation(a, "ref672"), self.allocation(a, "native")
        out += [f"- **同一条路由，在两种分辨率上把图分到了不同的分支。** {LEAD} 在 {A} 的测试图上，高风险且集中的一侧取 X_OO_8_FR 的从 "
                f"{was[LEAD, 'U_FR']['test_images']} 张变成 {now_[LEAD, 'U_FR']['test_images']} 张，取 X_OO_8_FO 的从 "
                f"{was[LEAD, 'U_FO']['test_images']} 张变成 {now_[LEAD, 'U_FO']['test_images']} 张；低风险一侧取 X_RO_2_LR 的从 "
                f"{was[LEAD, 'L_LR']['test_images']} 张变成 {now_[LEAD, 'L_LR']['test_images']} 张。"
                "各分支分到的测试图和校准图，672² 在左、原始分辨率在右：", "",
                f"{A}：", "", self.branches_moved(a), "", f"{B}：", "", self.branches_moved(b), ""]

        # ---- against the fixed compression and the full input
        for comparator in ("AP192", "D"):
            for metric in ("micro", "auroc", "ap"):
                assert set(sides("intervals_table2", a, metric, configs=ROUTES, comparator=comparator)[0]) == routes
            assert not any(sides("intervals_table2", a, "fp", configs=ROUTES, comparator=comparator))
        assert set(sides("intervals_table2", b, "micro", configs=ROUTES, comparator="AP192")[0]) == routes
        for metric in ("fp", "micro", "ap"):
            assert not any(sides("intervals_table2", b, metric, configs=ROUTES, comparator="D"))
        assert set(sides("intervals_table2", b, "auroc", configs=ROUTES, comparator="D")[0]) == routes
        out += ["### 相对固定压缩和全量输入", "",
                f"- **{A}。** 7 条路由对 AP192 和 D 都是：微小检出多、AUROC 高、AP 高，区间都不含 0；误报的差值区间都含 0。",
                f"- **{B}。** 7 条路由对 AP192 微小检出多、区间不含 0；对 D 的微小检出、误报、AP 的差值区间都含 0，AUROC 高、区间不含 0。",
                f"- 六个固定动作各自整库单独使用，微小检出：原始分辨率下 {A} {now(a, ACTIONS, 'micro')}、{B} {now(b, ACTIONS, 'micro')}；"
                f"672² 下是 {both(a, ACTIONS, 'ref672', 'micro')} 和 {both(b, ACTIONS, 'ref672', 'micro')}。",
                f"- AP192 和 D 自己从 672² 到原始分辨率（微小检出，张）：{A} 上 AP192 {count(a, 'AP192', 'ref672', 'micro')} → "
                f"{count(a, 'AP192', 'native', 'micro')}，D {count(a, 'D', 'ref672', 'micro')} → {count(a, 'D', 'native', 'micro')}；"
                f"{B} 上 AP192 {count(b, 'AP192', 'ref672', 'micro')} → {count(b, 'AP192', 'native', 'micro')}，"
                f"D {count(b, 'D', 'ref672', 'micro')} → {count(b, 'D', 'native', 'micro')}。", ""]

        # ---- the differences are nets of two-way flows
        gained = lambda ds: lowhigh([int(r["micro_gain"]) for r in self.first[ds].values()])
        lost = lambda ds: lowhigh([int(r["micro_loss"]) for r in self.first[ds].values()])
        for ds in DATASETS:
            for r in self.first[ds].values():
                for metric, group in (("micro", "micro"), ("tp", "positive"), ("fp", "normal")):
                    assert int(r[f"{group}_gain"]) - int(r[f"{group}_loss"]) == int(r[f"delta_{metric}"])
        lines = ["### 差值是两股对流的净结果", ""]
        for ds, name in zip(DATASETS, (A, B)):
            r = self.first[ds][LEAD]
            lines.append(f"- {LEAD} 在 {name} 上：微小检出新增 {r['micro_gain']} 张、消失 {r['micro_loss']} 张（净 {signed(r['delta_micro'])}）；"
                         f"误报新增 {r['normal_gain']} 张、消失 {r['normal_loss']} 张（净 {signed(r['delta_fp'])}）；"
                         f"异常检出新增 {r['positive_gain']} 张、消失 {r['positive_loss']} 张（净 {signed(r['delta_tp'])}）。"
                         f"17 个配置的微小检出新增在 {gained(ds)} 张之间，消失在 {lost(ds)} 张之间。")
        out += lines + [""]

        # ---- where the carried gates fall
        pooled = lambda ds, resolution, key: self.pooled(ds, "cal", resolution, key)
        moved = lambda ds, key: self.signal_moved(ds, key)[:3]
        listing = lambda items: "、".join(f"{p}（{x:.1f}% → {y:.1f}%）" for p, x, y in items)
        out += ["### 搬过去的门限落在哪里", "",
                f"- 全库合计，校准正常图里高于风险门（PKB0131 ≥ 1.255）的比例：{A} {pooled(a, 'ref672', RISK):.1f}% → "
                f"{pooled(a, 'native', RISK):.1f}%，{B} {pooled(b, 'ref672', RISK):.1f}% → {pooled(b, 'native', RISK):.1f}%；"
                f"高于集中度门（CP31 ≥ u）的比例：{A} {pooled(a, 'ref672', CONCENTRATION):.1f}% → "
                f"{pooled(a, 'native', CONCENTRATION):.1f}%，{B} {pooled(b, 'ref672', CONCENTRATION):.1f}% → "
                f"{pooled(b, 'native', CONCENTRATION):.1f}%。",
                f"- 按产品看有升有降。高于风险门的比例，{A} 上变动最大的三个产品是 {listing(moved(a, RISK))}；"
                f"{B} 上是 {listing(moved(b, RISK))}。",
                f"- 高于集中度门的比例，{A} 上变动最大的三个产品是 {listing(moved(a, CONCENTRATION))}；"
                f"{B} 上是 {listing(moved(b, CONCENTRATION))}。", ""]

        # ---- products that stand out
        out += ["### 明显失败的产品", "", self.flags_moved(a), "", self.flags_moved(b), ""]

        # ---- what a next round could look at
        one_sided = []
        for variant in VARIANTS:
            configs = self.variant_configs(variant)
            for ds, other in ((a, b), (b, a)):
                found = {metric: sides("intervals_variants", ds, metric, configs=configs) for metric in ("auroc", "ap")}
                elsewhere = {metric: sides("intervals_variants", other, metric, configs=configs) for metric in ("auroc", "ap")}
                if not any(any(found[m]) for m in found) or any(any(elsewhere[m]) for m in elsewhere):
                    continue
                parts = []
                for metric, label in (("auroc", "AUROC"), ("ap", "AP")):
                    up, down = found[metric]
                    if up or down:
                        names = [c.partition("@")[0] for c in up or down]
                        parts.append(f"{label} {'高' if up else '低'}（{'7 条路由全部' if len(names) == len(ROUTES) else '、'.join(names)}）")
                one_sided.append(f"{NAME[ds]} 的“{SHORT[variant]}”：" + "，".join(parts))
        out += ["### 下一轮可以跟进的对照", "",
                "- 计划列为第二轮可选、这一轮没跑的三项：固定 192 行预算；覆盖的八邻域放大；P61 低侧 16 的两组各 18 点窗。",
                "- 只在一个库上区间不含 0 的搬法差别：" + "；".join(one_sided) + "。另一个库上同样的比较区间含 0，先当作待核对的线索。",
                f"- 路由之间的先后：{A} 上 P58、P53 的三个点比 {LEAD} 多 "
                f"{lowhigh([count(a, c, 'native', 'micro') - count(a, LEAD, 'native', 'micro') for c in P58_P53])} 张微小检出；"
                f"{B} 上两组的误报是 {now(b, P58_P53, 'fp')} 对 {now(b, P61, 'fp')}。这些差的配对区间都含 0。",
                "- 数值口径：更大的图在不改注意力调用的前提下放不下，换了调用就换了特征（第 1 节）。",
                "- 被三条规则标出的产品（上一节）可以单独看，只是逐产品的样本很小。", "",
                "这些都是从同一批测试图上读出来的。要在其中挑一项往下做，需要另一批没有参与过挑选的图来核对。", ""]
        return "\n".join(out)


def render(results, runs=None, out=None, template=None):
    tables = Tables(results, runs or EXP / "runs")
    text = Path(template or HERE / "report.md.in").read_text(encoding="utf-8")
    for name, arg in dict.fromkeys(PLACEHOLDER.findall(text)):
        method = getattr(tables, name)
        value = method(arg) if arg else method()
        text = text.replace("{{" + name + (":" + arg if arg else "") + "}}", str(value))
    assert "{{" not in text, PLACEHOLDER.findall(text)
    target = Path(out) if out else Path(results) / "REPORT.md"
    target.write_text(text, encoding="utf-8")
    log("report written", target)
    return target


NUMBER = re.compile(r"[+\-]?\d[\d,]*(?:\.\d+)?")
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
SKIPPED = "scores_"  # per-image files: raw full-precision values, none of which the report quotes


def numbers(text):
    """The numbers of a piece of text. A thousands separator is dropped; every other comma
    separates two numbers, as between the cells of a table."""
    return NUMBER.findall(THOUSANDS.sub("", text).replace(",", " ").replace("−", "-").replace("–", "-"))


def leaves(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from leaves(item)
    else:
        yield value


def file_numbers(file):
    """The numbers of one table or record file, cell by cell and value by value, so that
    neighbouring cells are never glued into one number."""
    if file.suffix == ".csv":
        with file.open(newline="", encoding="utf-8") as fp:
            return [token for row in csv.reader(fp) for cell in row for token in numbers(cell)]
    if file.suffix == ".json":
        return [token for leaf in leaves(json.loads(file.read_text(encoding="utf-8"))) for token in numbers(str(leaf))]
    return numbers(file.read_text(encoding="utf-8"))


def forms(value):
    """Every way a table value may be printed in the report."""
    out = {str(int(value)) if value == int(value) else repr(value)}
    for digits in range(4):
        for scaled in (value, 100 * value):
            if digits == 0 and scaled == value and value != int(value):
                continue  # "1" is not a reading of 0.826
            out.add(f"{scaled:.{digits}f}".rstrip("0").rstrip(".") if digits else f"{scaled:.0f}")
            out.add(f"{abs(scaled):.{digits}f}".rstrip("0").rstrip(".") if digits else f"{abs(scaled):.0f}")
    return out


def printed(token):
    """A number as the report prints it, and only so: it must be a value of a table, or that
    value printed with fewer decimals or as a percentage. Rounding the printed number itself
    would let a wrong decimal pass whenever its integer part is a number somewhere."""
    value = float(token)
    text = token.rstrip("0").rstrip(".") if "." in token else token
    same = str(int(value)) if value == int(value) else repr(value)
    return {text.lstrip("+"), same, text.lstrip("+-"), same.lstrip("-")}


def verify(path=EXP / "results/REPORT.md", folders=None):
    """Numbers of the report that no table, ledger or record in results/, runs/ and configs/
    holds, in the printed form or as a rounded value or percentage."""
    folders = folders or (EXP / "results", EXP / "runs", EXP / "configs")
    known = set()
    for file in folder_files(folders):
        if file.suffix not in (".csv", ".json", ".md") or file.name.startswith(SKIPPED) \
                or file.resolve() == Path(path).resolve():
            continue
        for token in file_numbers(file):
            try:
                known |= forms(float(token))
            except ValueError:
                pass
    text = Path(path).read_text(encoding="utf-8")
    text = re.sub(r"[0-9a-f]{12,}|\d{4}-\d{2}-\d{2}|\b\d{1,2}:\d{2}(:\d{2})?\b|\d+\.\d+\.\d+", " ", text)
    missing = []
    for token in dict.fromkeys(numbers(text)):
        try:
            printed(token)
        except ValueError:
            continue
        if not printed(token) & known:
            missing.append(token)
    return missing


def folder_files(folders):
    for folder in folders:
        yield from sorted(Path(folder).rglob("*"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(EXP / "results"))
    ap.add_argument("--runs", default=str(EXP / "runs"))
    ap.add_argument("--out", default="")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    target = render(a.results, a.runs, a.out)
    if a.verify:
        missing = verify(target, (Path(a.results), Path(a.runs), EXP / "configs"))
        log("numbers without a source:", len(missing))
        for token in missing:
            print("  ", token)

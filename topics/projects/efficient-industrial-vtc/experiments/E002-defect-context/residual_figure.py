"""Render the exploratory E002 D comparisons directly from released design tables."""
import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import re

from curve_figures import FONT, GRID, MUTED, PALETTE, configure, plt
from ivt.spec import put, sha

K = ("192", "72")
OPS = {"defect-remove": "移除", "defect-add": "补入"}
POOLS = {"available": "各自可比", "common-editable": "共同可比", "common-same-swaps": "同图同数量"}
TASKS = {("visible", "location"): "定位正确率", ("visible", "type"): "类型正确率",
         ("visible", "binary"): "检出率", ("normal", "binary"): "正常误报率"}
HEADS = tuple(PALETTE)
METRICS = {"binary": "alarm_tau", "type": "correct_strict", "location": "correct_strict"}


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def read_table(root, manifest, name):
    total = 0
    for file, desc in sorted(manifest["files"].items()):
        if not re.fullmatch(name+r"(-[0-9]+)?\.csv", file):
            continue
        path = root/file
        ensure(path.stat().st_size == desc["bytes"] and sha(path) == desc["sha256"], "Edited table")
        with path.open(newline="", encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        ensure(len(rows) == desc["rows"], "Wrong table size")
        yield from rows
        total += len(rows)
    ensure(total == manifest["rows"][name] and total, "Missing table parts")


def estimate(row, field):
    n = int(row["n"])
    ensure(0 <= n == int(row["pieces"]) <= 96, "Expected one view per piece and side")
    lo, hi = row["ci95_lo"], row["ci95_hi"]
    draws = int(row["bootstrap_draws"])
    ensure((lo == "") == (hi == "") and draws == (2000 if lo else 0), "Incomplete interval")
    if not n:
        ensure(not row[field] and not lo, "An empty group cannot have an estimate")
        return 0, None, None, None
    value = float(row[field])*100
    bounds = (float(lo)*100, float(hi)*100) if lo else (None, None)
    limit = 200 if field == "difference" else 100
    ensure(abs(value) <= limit and (not lo or -limit <= bounds[0] <= bounds[1] <= limit), "Impossible value")
    return n, value, *bounds


def collect(rows):
    effects, paired = {}, {}
    for row in rows:
        kind = row["kind"]
        if ((row["phase"], row["contrast"], row["removal_scope"]) != ("first", "target-vs-ordinary", "all-matched")
                or row["metric"] != METRICS[kind]):
            continue
        data = paired if "reference" in row else effects
        key = (row["comparison"], row["k"], row["pool"], (row["visibility"], kind), row["head"])
        ensure(key not in data, "Duplicate estimate")
        if data is paired:
            ensure(row["reference"] == "pointwise", "Changed reference head")
        data[key] = estimate(row, "difference" if data is paired else "delta")
    expected = set(product(OPS, K, POOLS, TASKS, HEADS))
    ensure(effects.keys() == expected, "Incomplete D intervention grid")
    ensure(paired.keys() == set(product(OPS, K, tuple(POOLS)[1:], TASKS, HEADS[1:])), "Incomplete paired grid")
    for key, (n, value, _, _) in paired.items():
        other, base = effects[key], effects[(*key[:-1], HEADS[0])]
        ensure(n == other[0] == base[0], "Inconsistent common sample")
        ensure(not n or math.isclose(other[1] - base[1], value, abs_tol=2e-6), "Difference disagrees with effects")
    for op, k, task, head in product(OPS, K, TASKS, HEADS):
        a, b, c = (effects[op, k, pool, task, head][0] for pool in POOLS)
        ensure(a >= b >= c, "Common comparison exceeds eligibility")
    return effects, paired


def extent(series):
    values = [v for _, value, lo, hi in series for v in (value, lo, hi) if v is not None]
    lim = max(map(abs, values), default=0)
    step = next(s for s in (2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100) if 2*s >= lim)
    return [-2*step, -step, 0, step, 2*step]


def layout(paired):
    if not paired:
        return [(label, [(p, ("visible", "location"), h) for h in HEADS]) for p, label in POOLS.items()]
    return [(label, [("common-same-swaps", task, h) for h in HEADS[1:]]) for task, label in TASKS.items()]


def draw(table, paired, path, pin):
    groups = layout(paired)
    data = [(name, row, i, j) for i, (name, rows) in enumerate(groups) for j, row in enumerate(rows)]
    ticks = extent(table[(op, k, *key)] for op, k in product(OPS, K) for _, key, _, _ in data)
    title = ("同图同数量下，换评分头会改变干预效果吗？" if paired
             else "增删缺陷格后，定位正确率怎样变化？")
    sub = ("每项为残差头的干预差减逐格头的干预差。三头在同一张图上逐种子交换相同行数。"
           if paired else "每项为操作缺陷格与操作等量匹配普通格的严格定位正确率之差。三行一组，按比较条件逐步收窄。")
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), dpi=155)
    fig.subplots_adjust(left=.213, right=.877, bottom=.139, top=.796, wspace=.52, hspace=.5)
    fig.text(.04, .953, "E002    /    REAL-IAD     ·     设计组     /     探索性补查", fontsize=10.5,
             weight="bold", color="#007B68")
    fig.text(.04, .906, title, fontsize=20, weight="bold")
    fig.text(.04, .865, sub+"   K 为保留行数。单位为百分点。", color=MUTED, fontsize=10.8)
    for (i, op), (j, k) in product(enumerate(OPS), enumerate(K)):
        ax = axes[i, j]
        ax.set_xlim(ticks[0]*1.06, ticks[-1]*1.06)
        ax.set_xticks(ticks)
        ax.set_yticks([])
        ax.tick_params(labelsize=9.6)
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.axvline(0, lw=1.05, c="#8196A9")
        ax.text(0., 1.065, f"{OPS[op]}  ·  K = {k}", transform=ax.transAxes, weight="bold", fontsize=12)
        for x, label in ((1.175, "头间差" if paired else "差值"), (1.321, "件数")):
            ax.text(x, 1.065, label, transform=ax.transAxes, ha="right", fontsize=9.4, color=MUTED)
        ax.set_ylim(len(data)-.32+(len(groups)-1)*.54, -.68)
        tr = ax.get_yaxis_transform()
        for line, (name, (pool, task, head), group, within) in enumerate(data):
            label, color, marker = PALETTE[head]
            y = line + group*.54
            if group % 2:
                ax.axhspan(y-.5, y+.5, color="#F3F7F9", lw=0, zorder=-1)
            if j == 0:
                ax.text(-.033, y, label, transform=tr, color=color, ha="right", va="center", fontsize=9.9)
                if within == 0:
                    middle = y+(len(groups[group][1])-1)/2
                    ax.text(-.66, middle, name, transform=tr, weight="bold", va="center", fontsize=10.2)
            n, value, lo, hi = table[op, k, pool, task, head]
            entry = "缺测" if not n else ("0.00" if abs(value) < .005 else f"{value:+.2f}")
            ax.text(1.175, y, entry, transform=tr, fontsize=9.75, color=color if n else MUTED,
                    weight="bold" if n else "normal", ha="right", va="center")
            ax.text(1.321, y, str(n), transform=tr, ha="right", va="center", fontsize=9.75, color=MUTED)
            if n:
                if lo is not None:
                    ax.plot([lo, hi], [y, y], lw=2.1, c=color, solid_capstyle="round")
                ax.plot(value, y, marker=marker, ms=6.8, mec=color, mfc=color if lo is not None else "white")
    footer = ("可见图报告定位、类型与共同阈值检出。正常图在配对位置做假干预。头间差只比较干预响应，不能说明哪个头原始答题更准。"
              if paired else "共同可比要求三头都能编辑且存在定位真值。同图同数量还要求三头每个种子的交换数量一致，位置和周围视觉行仍可能不同。")
    fig.text(.04, .062, footer, fontsize=10, color=MUTED)
    fig.text(.04, .027, "先对每件实物的三个编辑种子取均值，再按品类内实物重抽 2,000 次。横线为单项 95% 区间，可缩成一点。空心点表示无法重抽。",
             fontsize=10, color=MUTED)
    fig.savefig(path, metadata={"Source": pin})
    plt.close(fig)


def build(root, pin, fonts, output):
    path = root/"evidence.json"
    ensure(sha(path) == pin, "Unverified aggregate manifest")
    m = json.loads(path.read_bytes())
    ensure(m["schema"] == "e002-design-residual-d-effects-v1" and m["role"] == "design"
           and m["heads"] == list(HEADS) and m["views_by_visibility"] == {"normal": 96, "visible": 96}
           and m["cross_head"]["evidence"]["mismatches"] == 0, "Expected the full replay-verified design")
    tables = ("d-visible-choices", "d-visible-detection", "d-normal-sham-alarms", "d-paired-head-differences")
    effects, paired = collect(r for name in tables for r in read_table(root, m, name))
    configure(fonts)
    output.mkdir()
    draw(effects, False, output/"location.png", pin)
    draw(paired, True, output/"paired.png", pin)
    put(output/"sources.json", dict(evidence=pin, tables=tables, fonts=FONT, code=sha(Path(__file__)),
        phase="first", contrast="target-vs-ordinary", scope="all-matched",
        files={p.name: sha(p) for p in sorted(output.glob("*.png"))}))
    print(sha(output/"sources.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "sha256", "fonts", "output"):
        p.add_argument("--"+name, type=str if name == "sha256" else Path, required=True)
    a = p.parse_args()
    build(a.source, a.sha256, a.fonts, a.output)

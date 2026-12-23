"""Display the independent full-forward and instrumented S0 timing series."""
import argparse
import csv
import json
from pathlib import Path

from curve_figures import FONT, GRID, INK, MUTED, PALETTE, configure, plt
from ivt.spec import put, sha

PARTS = (("cast", "转换"), ("norm", "归一化"), ("aggregate_concat", "聚合拼接"),
         ("linear1", "线性 1"), ("gelu", "GELU"), ("linear2", "线性 2"))


def build(root, pin, fonts, output):
    file, e = root/"costs.csv", root/"evidence.json"
    if sha(e) != pin or json.loads(e.read_bytes())["files"][file.name]["sha256"] != sha(file):
        raise ValueError("Expected the locked S0 costs")
    with file.open(newline="") as f:
        source = [r for r in csv.DictReader(f) if r["phase"] == "pooled"]
    rows = {(r["run_id"], r["head"], r["metric"]): r for r in source}
    ids = sorted(json.loads(e.read_bytes())["runs"])
    if (len(ids) != 2 or len(rows) != len(source)
            or not all(r["n"] == "1024" and r["unit"] == "us" for r in rows.values())):
        raise ValueError("Expected pooled two-round estimates")
    configure(fonts)
    fig = plt.figure(figsize=(12, 5.55), dpi=160)
    fig.text(.04, .91, "同一批 512 张图，局部残差头打分最慢", fontsize=19, weight="bold")
    fig.text(.04, .837, "E003    /    同卡 A、B 两个进程，每个进程正反两轮   ·   B1   ·   576 行   ·   单位为微秒",
             fontsize=10.8, color=MUTED)
    fig.text(.04, .735, "完整前向   ·   同步墙钟", fontsize=12, weight="bold")
    fig.text(.52, .735, "单独插桩   ·   CUDA 事件分段中位数", fontsize=12, weight="bold")
    left = fig.add_axes([.159, .207, .318, .439])
    right = fig.add_axes([.52, .207, .44, .439])
    left.set_xlim(0, 700)
    left.set_xticks([0, 200, 400, 600])
    right.set_xlim(0, len(PARTS))
    right.set_xticks([i+.5 for i in range(len(PARTS))], [label for _, label in PARTS])
    right.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, pad=5, labelsize=9.5)
    for ax in (left, right):
        ax.set_ylim(6.2, -.48)
        ax.set_yticks([])
        ax.tick_params(labelsize=9.5)
    left.grid(axis="x", color=GRID)
    right.set_frame_on(False)
    for i, (head, (label, color, _)) in enumerate(PALETTE.items()):
        for j, rid in enumerate(ids):
            y = 2.38*i + j
            r = rows[rid, head, "wall"]
            lo, med, hi = (float(r[k]) for k in ("p05", "p50", "p95"))
            if not 0 < lo <= med <= hi <= 700:
                raise ValueError("Clipped timing")
            left.text(-.374, y, label+"   "+"AB"[j], va="center", transform=left.get_yaxis_transform(),
                      weight="bold", color=color, size=10)
            left.barh(y, med, height=.68, alpha=.14, color=color)
            left.plot([lo, hi], [y, y], c=color, lw=1.9)
            left.plot([med], [y], marker="o", ms=5, color=color)
            left.text(med-33, y, f"{med:.1f}", ha="right", va="center", color=INK, weight="bold", size=9.5)
            for k, (segment, _) in enumerate(PARTS):
                missing = head == "pointwise" and segment == "aggregate_concat"
                val = 0. if missing else float(rows[rid, head, "cuda_"+segment]["p50"])
                if not 0 <= val <= 260:
                    raise ValueError("Unexpected operator median")
                tone = plt.get_cmap("Blues")(.085+.82*val/260)
                right.barh(y, .954, left=k+.023, height=.9, color=tone)
                right.text(k+.5, y, "无" if missing else f"{val:.1f}", va="center", ha="center",
                           size=9.7, color="white" if val >= 160 else INK)
    fig.text(.04, .093, "左图圆点为中位数，短线为第 5 到第 95 百分位。右图颜色越深表示耗时越长。两图来自各自的前向，分段不能相加还原墙钟。", fontsize=9.6, color=MUTED)
    fig.text(.04, .036, "在显存中的 BF16 特征上打分，止于 576 个 FP32 分数。不含视觉编码、排序、位置处理和 7B 生成。", fontsize=9.6, color=MUTED)
    output.mkdir()
    out = output/"heads.png"
    fig.savefig(out, metadata={"Source": pin})
    plt.close(fig)
    put(output/"sources.json", dict(evidence=pin, table=sha(file), runs=ids, code=sha(Path(__file__)), fonts=FONT,
                                   files={out.name: sha(out)}))
    print(sha(output/"sources.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "sha256", "fonts", "output"):
        parser.add_argument("--"+name, required=True, type=str if name=="sha256" else Path)
    args = parser.parse_args()
    build(args.source, args.sha256, args.fonts, args.output)

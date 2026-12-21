"""Display accuracy, ranking and losses at the same frozen epoch on two splits."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from curve_figures import PALETTE, GRID, MUTED, INK, EPOCHS, FONT, Line2D, plt, configure, load_data, sha
from matplotlib.ticker import MaxNLocator

COLORS = ("#007568", "#C24A1F", "#416994")
SERIES = ("训练全体 4,096", "验证 512", "训练中正常与可见 2,732")
TASKS = {
    "loss-ranking": ("训练与验证的逐格分数",
                     [("replay_bce", "加权 BCE"), ("grid_auroc", "格级 AUROC"),
                      ("grid_ap", "格级 AP"), ("grid_balanced_accuracy", "格级平衡准确率（%）")]),
    "accuracy-image": ("格级准确率与图像级读出",
                       [("grid_accuracy", "格级准确率（%）"), ("max_accuracy", "图级准确率（%）"),
                        ("max_auroc", "图级 AUROC"), ("max_ap", "图级 AP")]),
}


def prepare(rows, design):
    keyed = {(r["head"], int(r["epoch"]), r["population"]): r for r in rows}
    expect = {(h, e, s) for h in PALETTE for e in EPOCHS for s in ("train", "normal_visible")}
    if len(rows) != len(keyed) or set(keyed) != expect:
        raise ValueError("incomplete or duplicate epochs")
    points = {}
    for head in PALETTE:
        curves = [[], [], []]
        if tuple(int(r["epoch"]) for r in design[head]) != EPOCHS:
            raise ValueError("development points changed")
        for dev in design[head]:
            curves[1].append(dict(dev, replay_bce=dev["validation_bce"]))
            for index, pop, n in ((0, "train", 4096), (2, "normal_visible", 2732)):
                r = keyed[head, int(dev["epoch"]), pop]
                if (r["design_logits_sha256"] != dev["logits_sha256"]
                        or r["validation_bce"] != dev["validation_bce"]
                        or r["online_train_bce"] != dev["train_bce"]
                        or int(r["grid_n"]) != n * 576 or int(r["grid_positive"]) != 9757
                        or int(r["max_n"]) != n or int(r["max_positive"]) != 1365):
                    raise ValueError("split, epoch or validation mismatch")
                curves[index].append(r)
        for _, tasks in TASKS.values():
            for key, _ in tasks:
                y = np.array([[float(row[key]) for row in split] for split in curves])
                if not np.isfinite(y).all() or y.min() < 0 or key != "replay_bce" and y.max() > 1:
                    raise ValueError("invalid metric")
                points[head, key] = y * (100 if key.endswith("accuracy") else 1)
    return points


def render(points, title, tasks):
    fig, axs = plt.subplots(len(tasks), 3, figsize=(12.55, 10.85), dpi=155, sharey="row",
                            gridspec_kw=dict(top=.823, bottom=.09, left=.09, right=.977, hspace=.48, wspace=.115))
    fig.text(.046, .966, "E003   /   REAL-IAD     •     S0", weight="bold", color=COLORS[0], size=12)
    fig.text(.046, .918, title, weight="bold", size=21, color=INK)
    fig.text(.046, .88, "每列同一个头，三组用同一轮末权重。竖线标出第 4 和第 20 轮。横轴为对数刻度，按实际保存的 32 个轮次取点。",
             size=11, color=MUTED)
    styles = [dict(color=COLORS[i], linewidth=(2., 2., 1.45)[i], linestyle=("-", "-", (0, (4, 2)))[i],
                   marker=("o", "s", None)[i], markersize=2.65, markeredgewidth=0) for i in range(3)]
    fig.legend(handles=[Line2D([], [], label=label, **style) for label, style in zip(SERIES, styles)],
               loc="upper right", bbox_to_anchor=(.987, .991), ncol=3, frameon=False, fontsize=10.5,
               handlelength=2.3, columnspacing=1.6)
    for col, (head, (name, _, _)) in enumerate(PALETTE.items()):
        for rid, (key, label) in enumerate(tasks):
            ax = axs[rid, col]
            ax.set_title((name + "   ·   " if rid == 0 else "") + label, weight="bold", loc="left",
                         pad=8, fontsize=11.5, color=INK)
            ax.set_xscale("log")
            ax.set_xlim(.91, 160)
            ax.set_xticks([1, 2, 4, 8, 20, 40, 80, 140], ["1", "2", "4", "8", "20", "40", "80", "140"])
            ax.minorticks_off()
            ax.tick_params(labelsize=9.2, pad=4)
            ax.grid(axis="y", color=GRID, linewidth=.75)
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.margins(y=.09)
            for x in (4, 20):
                ax.axvline(x, lw=1.05, color="#B7C4CE", zorder=0)
            for line, style in zip(points[head, key], styles):
                ax.plot(EPOCHS, line, **style)
    fig.text(.047, .035, "图级分数取 576 格最大值。准确率以分数严格大于零判正。训练全体含 1,364 个当前缺陷不可见的视角，均按负例计。",
             color=MUTED, size=10)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fonts", type=Path, required=True)
    args = parser.parse_args()
    path = args.source / "evidence.json"
    if sha(path) != args.sha256 or args.output.exists():
        raise ValueError("need verified measurements and a new output directory")
    evidence = json.loads(path.read_bytes())
    root = Path(__file__).resolve().parent / "results"
    if (sha(args.source / "metrics.csv") != evidence["table_sha256"]
            or sha(root / "curves/evidence.json") != evidence["curves_sha256"]
            or evidence["count"] != evidence["validation_exact"] or evidence["count"] != len(EPOCHS) * 3):
        raise ValueError("invalid replay tables")
    design, _ = load_data(root)
    with (args.source / "metrics.csv").open(encoding="utf-8", newline="") as handle:
        points = prepare(list(csv.DictReader(handle)), design)
    configure(args.fonts)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "images"
        stage.mkdir()
        files = {}
        for slug, (title, tasks) in TASKS.items():
            fig = render(points, title, tasks)
            file = stage / (slug + ".png")
            fig.savefig(file, metadata={"Software": "VTC Research"})
            plt.close(fig)
            files[file.name] = sha(file)
        sources = dict(code=sha(Path(__file__)), styles=sha(Path(__file__).with_name("curve_figures.py")),
                       fonts=FONT, input=args.sha256, files=files)
        (stage / "sources.json").write_text(json.dumps(sources, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(sha(args.output / "sources.json"))


if __name__ == "__main__":
    main()

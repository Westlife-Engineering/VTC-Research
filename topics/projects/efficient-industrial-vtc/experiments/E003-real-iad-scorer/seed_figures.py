"""Render the fixed 20-epoch E003 seed sensitivity export on CPU."""
from __future__ import annotations

import argparse
import csv
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import re

from curve_figures import GRID, INK, MUTED, PALETTE, configure, plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter


SEEDS = {
    42: ("#07647C", "-"),
    43: ("#AB5024", (0, (5, 2))),
    44: ("#6952A2", (0, (2, 1.7))),
}
HEADS = {head: values[0] for head, values in PALETTE.items()}
EPOCHS = range(1, 21)
BUDGETS = (72, 192)
SCHEMA = "e003-s0-seed-sensitivity-v1"
SCOPE = "local-measurement: frozen train and design"
REFERENCE = "62690f5297cad24d56cd5217ebd933329ccf164fb6a1fa0f326fd623f92a475d"
CACHE = {
    "train": "9b829839c23853274bd40e915165f88df091b66970bd39a887f59bba62261785",
    "design": "adae936f051dccd2e3580519571e797b4860df244c3108829e1a815d4d5e9ef8",
}
METRIC_MAX = {
    "train_bce": math.inf,
    "design_bce": math.inf,
    "cell_auroc": 1,
    "cell_ap": 1,
    **{f"{metric}_{k}": 1 for k in BUDGETS for metric in ("recall", "hit")},
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def read_table(root, name, evidence):
    payload = (root / f"{name}.csv").read_bytes()
    require(digest(payload) == evidence[f"{name}_sha256"], f"{name}.csv: SHA-256 mismatch")
    reader = csv.DictReader(StringIO(payload.decode("utf-8"), newline=""))
    rows = list(reader)
    require(len(set(reader.fieldnames or ())) == len(reader.fieldnames or ())
            and all(None not in row and None not in row.values() for row in rows),
            f"{name}.csv: malformed columns")
    return rows


def read_metrics(row, key):
    values = {}
    for metric, maximum in METRIC_MAX.items():
        value = float(row[metric])
        require(math.isfinite(value) and 0 <= value <= maximum, f"{key}: invalid {metric}")
        values[metric] = value
    for k in BUDGETS:
        require(int(row[f"visible_n_{k}"]) == 256 and int(row[f"categories_{k}"]) == 24,
                f"{key}: unexpected retention denominator")
        require(values[f"recall_{k}"] <= values[f"hit_{k}"], f"{key}: recall exceeds hit rate")
    for metric in ("recall", "hit"):
        require(values[f"{metric}_72"] <= values[f"{metric}_192"],
                f"{key}: {metric} decreases at the larger budget")
    return values


def load_data(root, expected_evidence=None):
    payload = (root / "evidence.json").read_bytes()
    evidence_sha256 = digest(payload)
    require(expected_evidence is None or evidence_sha256 == expected_evidence,
            "evidence.json: SHA-256 mismatch")
    evidence = json.loads(payload)
    require(evidence["schema"] == SCHEMA and evidence["scope"] == SCOPE
            and evidence["epoch"] == EPOCHS[-1] and evidence["reference_final_sha256"] == REFERENCE
            and {k: v["sha256"] for k, v in evidence["cache"].items()} == CACHE,
            "unexpected seedcheck protocol")
    planned = {(seed, head) for seed in SEEDS for head in HEADS}
    arms = {f"{seed}/{head}": (seed, head) for seed, head in planned}
    require(evidence["arms"].keys() <= arms.keys(), "unexpected seed or head in evidence")
    arm_status = {arms[name]: value for name, value in evidence["arms"].items()}
    reference = {(42, head) for head in HEADS}
    require(reference <= arm_status.keys(), "missing seed-42 reference arm")
    require(evidence["complete"] is (arm_status.keys() == planned), "incorrect completeness in evidence")

    summaries = {}
    for row in read_table(root, "heads", evidence):
        key = (int(row["seed"]), row["head"])
        require(key in arm_status and key not in summaries, f"{key}: unexpected or duplicate head summary")
        info = arm_status[key]
        require((row["run_id"], row["gpu_uuid"]) == (info["run_id"], info["gpu_uuid"])
                and row["run_id"] and row["gpu_uuid"], f"{key}: head identity mismatch")
        summaries[key] = row
    require(summaries.keys() == arm_status.keys(), "head summaries differ from evidence")

    indexed = {key: {} for key in arm_status}
    for row in read_table(root, "epochs", evidence):
        key = (int(row["seed"]), row["head"])
        epoch = int(row["epoch"])
        require(key in indexed and row["run_id"] == arm_status[key]["run_id"],
                f"{key}: epoch identity mismatch")
        require(epoch in EPOCHS and epoch not in indexed[key] and int(row["step"]) == 256 * epoch,
                f"{key}: unexpected or duplicate epoch {epoch}")
        require(all(re.fullmatch(r"[0-9a-f]{64}", row[field])
                    for field in ("checkpoint_sha256", "logits_sha256")), f"{key}: malformed epoch digest")
        require(row["selected"] in ("True", "False"), f"{key}: malformed selection flag")
        indexed[key][epoch] = read_metrics(row, (key, epoch)) | {"selected": row["selected"] == "True"}

    curves = {}
    for key, by_epoch in indexed.items():
        require(by_epoch.keys() == set(EPOCHS), f"{key}: incomplete epoch range")
        points = [by_epoch[epoch] for epoch in EPOCHS]
        low = min(EPOCHS, key=lambda epoch: by_epoch[epoch]["design_bce"])
        row = summaries[key]
        require([epoch for epoch in EPOCHS if by_epoch[epoch]["selected"]] == [low]
                and int(row["selected_epoch"]) == low, f"{key}: inconsistent validation minimum")
        for prefix, epoch in (("selected_", low), ("epoch20_", EPOCHS[-1])):
            source = {field.removeprefix(prefix): value for field, value in row.items()
                      if field.startswith(prefix)}
            values = read_metrics(source, (key, prefix))
            require(all(by_epoch[epoch][name] == value for name, value in values.items()),
                    f"{key}: endpoint differs from epoch table")
        curves[key] = {"epochs": points, "low": low}

    provenance = {
        "schema": "e003-seed-figures-v1",
        "inputs": {"evidence.json": evidence_sha256, "epochs.csv": evidence["epochs_sha256"],
                   "heads.csv": evidence["heads_sha256"]},
        "arms": {f"{seed}/{head}": summaries[(seed, head)]["run_id"]
                 for seed in SEEDS for head in HEADS if (seed, head) in curves},
        "missing_arms": [f"{seed}/{head}" for seed in SEEDS for head in HEADS
                         if (seed, head) not in curves],
    }
    return curves, provenance


def canvas(title, subtitle, footer, *, width=12.7):
    fig = plt.figure(figsize=(width, 6.45), dpi=160)
    fig.text(.055, .958, title, fontsize=20, weight="bold", va="top")
    fig.text(.055, .883, subtitle, fontsize=11, color=MUTED, va="top")
    fig.text(.055, .041, footer, fontsize=9.4, color=MUTED)
    return fig


def legend(fig, handles):
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.05, .836),
               ncol=len(handles), frameon=False, handlelength=2.15, columnspacing=1.7,
               borderaxespad=0)


def axes_style(ax, grid_axis):
    ax.grid(axis=grid_axis, color=GRID, linewidth=.75)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9.5, pad=5)


def loss_figure(curves):
    fig = canvas("三个随机种子的训练与验证损失",
                 "每个头从头训练 20 轮。训练用 4,096 个视角，验证用 512 个设计视角，正格权重为 20。",
                 "横轴为训练轮次。同排纵轴共用刻度。每列标注缺测种子，灰带标出第 20 轮。")
    handles = [Line2D([], [], color=color, ls=style, lw=2, label=f"种子 {seed}")
               for seed, (color, style) in SEEDS.items()]
    handles.append(Line2D([], [], ls="none", marker="D", mfc="white", mec=INK,
                          label="各曲线的验证 BCE 最低点"))
    legend(fig, handles)

    grid = fig.add_gridspec(2, 3, left=.084, right=.974, top=.726, bottom=.134,
                            hspace=.44, wspace=.15)
    for row, (metric, label) in enumerate((("train_bce", "训练 BCE"), ("design_bce", "验证 BCE"))):
        values = [p[metric] for arm in curves.values() for p in arm["epochs"]]
        pad = max((max(values) - min(values)) * .08, .001)
        for col, (head, name) in enumerate(HEADS.items()):
            ax = fig.add_subplot(grid[row, col])
            axes_style(ax, "y")
            ax.set_xlim(.45, 20.7)
            ax.set_ylim(max(0, min(values)-pad), max(values)+pad)
            ax.set_xticks([1, 4, 8, 12, 16, 20])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(labelleft=col == 0)
            if col == 0:
                ax.set_ylabel(label, fontsize=11)
            if row == 0:
                ax.set_title(name, loc="left", fontsize=13, weight="bold", pad=9)
                missing = "、".join(str(seed) for seed in SEEDS if (seed, head) not in curves)
                if missing:
                    ax.text(.99, 1.04, f"缺测 {missing}", transform=ax.transAxes,
                            ha="right", color=MUTED, fontsize=9.5)
            ax.axvspan(19.55, 20.45, color="#EEF3F7")
            for seed, (color, style) in SEEDS.items():
                arm = curves.get((seed, head))
                if arm is None:
                    continue
                y = [point[metric] for point in arm["epochs"]]
                ax.plot(EPOCHS, y, color=color, ls=style, lw=1.72)
                if row == 1:
                    low = arm["low"]
                    ax.plot(low, y[low-1], marker="D", mfc="white", mec=color, mew=1.4, ms=6,
                            zorder=4)
    return fig


def retention_figure(curves):
    fig = canvas("验证低谷与第 20 轮保留了多少缺陷格",
                 "在 256 张可见缺陷图上，每图从 576 行中选得分最高的 72 或 192 行。缺陷格召回先取类内均值，再对 24 类等权平均。",
                 "纵轴为种子。同排横轴共用刻度。右侧为第 20 轮减去低谷轮的宏召回差，单位为百分点。",
                 width=13)
    legend(fig, [Line2D([], [], ls="none", marker=marker, mfc=fill, mec=INK, ms=6, label=label)
                 for marker, fill, label in (("D", "white", "验证 BCE 最低轮"),
                                             ("o", INK, "第 20 轮"))])
    grid = fig.add_gridspec(2, 3, left=.088, right=.916, top=.708, bottom=.14,
                            wspace=.43, hspace=.51)
    for row, k in enumerate(BUDGETS):
        metric = f"recall_{k}"
        values = [arm["epochs"][epoch-1][metric] for arm in curves.values()
                  for epoch in (arm["low"], EPOCHS[-1])]
        pad = max((max(values)-min(values)) * .12, .0009)
        for col, (head, name) in enumerate(HEADS.items()):
            ax = fig.add_subplot(grid[row, col])
            axes_style(ax, "x")
            ax.set_xlim(max(0, min(values)-pad), min(1, max(values)+pad))
            ax.set_ylim(2.55, -.55)
            ax.set_yticks(range(len(SEEDS)), list(SEEDS))
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
            if col == 0:
                ax.set_ylabel(f"保留 {k} 行", fontsize=11, labelpad=12)
            if row == 0:
                ax.set_title(name, loc="left", fontsize=13, weight="bold", pad=9)
            for y, (seed, (color, _)) in enumerate(SEEDS.items()):
                arm = curves.get((seed, head))
                if arm is None:
                    ax.text(.045, y, "缺测", ha="left", va="center", transform=ax.get_yaxis_transform(),
                            color=MUTED, fontsize=9)
                    continue
                first, last = (arm["epochs"][epoch-1][metric] for epoch in (arm["low"], EPOCHS[-1]))
                ax.plot([first, last], [y, y], color=color, lw=1.6)
                ax.plot(first, y, marker="D", mfc="white", mec=color, mew=1.2, ms=7, clip_on=False)
                ax.plot(last, y, marker="o", color=color, ms=4.2, clip_on=False)
                delta = (last-first)*100
                delta_label = f"{delta:+.2f}" if round(delta, 2) else "0.00"
                ax.text(1.035, y, delta_label, ha="left", va="center", color=color, fontsize=9.3,
                        transform=ax.get_yaxis_transform())
    return fig


def render(root, out, fonts, expected_evidence=None):
    curves, provenance = load_data(root, expected_evidence)
    configure(fonts)
    out.mkdir(exist_ok=False)
    sources = provenance["inputs"]
    for name, plot in (("loss", loss_figure), ("recall", retention_figure)):
        fig = plot(curves)
        fig.savefig(out / f"{name}.png", metadata={"Software": "E003 seed_figures.py",
                                                   "Description": json.dumps(sources, sort_keys=True)})
        plt.close(fig)
    (out / "figure-sources.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, required=True, help="directory containing the seedcheck tables")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--fonts", type=Path, required=True, help="directory with the locked CJK OTFs")
    parser.add_argument("--evidence-sha256", help="optional SHA-256 from the verified seedcheck export")
    args = parser.parse_args()
    render(args.source, args.out, args.fonts, args.evidence_sha256)


if __name__ == "__main__":
    main()

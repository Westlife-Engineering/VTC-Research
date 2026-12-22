"""Render private E009 case figures and write a sample-ID manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as colors
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
import numpy as np
from PIL import Image

from inputs import DATASETS, HERE, METHODS, cohort, records
from plots import COLORS as METHOD_COLORS, DATASET_LABELS, LABELS
from run import accepted, paired


SELECTORS = METHODS[2:]
GRID = 24
EXTENT = (0, GRID, GRID, 0)
GROUPS = (
    "Anomaly detected by P61 and missed by Fourier",
    "Anomaly detected by Fourier and missed by P61",
    "Anomaly detected by Vanilla and missed by all five compressed methods",
    "Anomaly missed by Vanilla and detected by both Fourier and P61",
    "Anomaly missed by a selector that retained every defect-intersecting cell",
    "Normal image flagged by at least one method",
)
MANIFEST_FIELDS = (
    "run_id", "dataset", "group", "criterion", "status", "eligible", "eligible_unused",
    "sample_id", "reused", "qualifying_methods",
)


def group_membership(rows):
    """Return a qualifying method list for each matching group."""
    if set(rows) != set(METHODS):
        raise ValueError("Each case candidate requires six paired predictions")
    labels = {row["label"] for row in rows.values()}
    grids = {row["gt_count"] for row in rows.values()}
    if len(labels) != 1 or len(grids) != 1:
        raise ValueError("Label or defect grid disagrees across paired predictions")
    label, = labels
    grid, = grids
    if type(label) is not int or label not in (0, 1):
        raise ValueError("Unexpected case label")

    alarm = {}
    for method, row in rows.items():
        if type(row["alarm"]) is not bool or row["alarm"] != (row["score"] > row["threshold"]):
            raise ValueError(f"Invalid calibrated decision for {method}")
        alarm[method] = row["alarm"]

    qualifying = {}
    if label:
        if alarm["P61"] and not alarm["Fourier"]:
            qualifying[1] = ["P61"]
        if alarm["Fourier"] and not alarm["P61"]:
            qualifying[2] = ["Fourier"]
        if alarm["Vanilla"] and not any(alarm[method] for method in METHODS[1:]):
            qualifying[3] = ["Vanilla"]
        if not alarm["Vanilla"] and alarm["Fourier"] and alarm["P61"]:
            qualifying[4] = ["Fourier", "P61"]
        missed_after_covering = [
            method for method in SELECTORS
            if grid is not None and grid > 0 and rows[method]["covered"] == grid and not alarm[method]
        ]
        if missed_after_covering:
            qualifying[5] = missed_after_covering
    elif any(alarm.values()):
        qualifying[6] = [method for method in METHODS if alarm[method]]
    return qualifying


def read_joined(path):
    """Collect test rows by dataset and sample, rejecting duplicate methods."""
    datasets = {ds: {} for ds in DATASETS}
    for row in records(path):
        if row["split"] != "test":
            continue
        methods = datasets[row["dataset"]].setdefault(row["id"], {})
        if row["method"] in methods:
            raise ValueError(f"Duplicate test prediction for {row['dataset']} {row['id']} {row['method']}")
        methods[row["method"]] = row
    return datasets


def select_cases(dataset, samples, run_id, seed):
    """Traverse the frozen group order, preferring samples unused in earlier groups."""
    pools = {group: {} for group in range(1, len(GROUPS) + 1)}
    for sample_id, rows in samples.items():
        for group, qualifying in group_membership(rows).items():
            pools[group][sample_id] = qualifying
    rng = random.Random(seed)
    used = set()
    manifest = []
    for group, criterion in enumerate(GROUPS, start=1):
        pool = pools[group]
        unused = sorted(set(pool) - used)
        eligible = unused or sorted(pool)
        chosen = rng.choice(eligible) if eligible else None
        manifest.append(dict(
            run_id=run_id,
            dataset=dataset,
            group=group,
            criterion=criterion,
            status="selected" if chosen is not None else "empty",
            eligible=len(pool),
            eligible_unused=len(unused),
            sample_id=chosen,
            reused=chosen in used if chosen is not None else None,
            qualifying_methods="|".join(pool[chosen]) if chosen is not None else None,
        ))
        if chosen is not None:
            used.add(chosen)
    return manifest


def read_pixels(sample):
    from audit_inputs import check_mask

    raw = Path(sample["image_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sample["sha256"]:
        raise ValueError(f"Image SHA256 mismatch for {sample['id']}")
    with Image.open(io.BytesIO(raw)) as opened:
        image = opened.convert("RGB")
    if (list(image.size) != sample["size"]
            or hashlib.sha256(image.tobytes()).hexdigest() != sample["pixel_sha"]):
        raise ValueError(f"Decoded RGB mismatch for {sample['id']}")

    check_mask(sample)
    mask = None
    if sample["gold"]:
        with Image.open(sample["mask_path"]) as opened:
            pixels = np.asarray(opened.convert("RGB") if opened.mode == "P" else opened)
            if pixels.ndim == 3:
                pixels = pixels[..., :3].max(axis=2)
            mask = pixels > 0
    return image, mask


def raw_cases(cfg, dataset, samples, manifest):
    ids = {row["sample_id"] for row in manifest if row["sample_id"] is not None}
    root = Path(cfg["root"])
    rows = cohort(dataset)["test"]
    if set(samples) != {sample["id"] for sample in rows}:
        raise ValueError(f"Joined test sample IDs differ from the frozen {dataset} cohort")
    folder = accepted(root, dataset, "test")
    selected = {}
    for sample, data in paired(cfg, folder, dataset, "test", rows):
        sample_id = sample["id"]
        if sample_id not in ids:
            continue
        predictions = samples[sample_id]
        for method, row in predictions.items():
            if row["score"] != data[method]["score"] or row["label"] != int(sample["gold"]):
                raise ValueError(f"Joined predictions differ from raw evidence: {sample_id} {method}")
        image, mask = read_pixels(sample)
        residual = np.asarray(data["Fourier"]["residual"], dtype=np.float32).reshape(GRID, GRID)
        if np.any(~np.isfinite(residual)) or np.any(residual < 0):
            raise ValueError(f"Invalid Fourier residual for {sample_id}")
        selections = {method: data[method]["selected"] for method in SELECTORS}
        selected[sample_id] = dict(image=image, mask=mask, residual=residual,
                                   selected=selections, predictions=predictions)
    if set(selected) != ids:
        raise ValueError(f"Missing private case evidence for {dataset}")
    return selected


def contour(ax, mask):
    if mask is None:
        return
    height, width = mask.shape
    # The half-pixel limits preserve the native mask under direct resize, including edge pixels.
    x = (np.arange(width + 2) - 0.5) * GRID / width
    y = (np.arange(height + 2) - 0.5) * GRID / height
    outline = ax.contour(x, y, np.pad(mask, 1), levels=[0.5], colors=["#ffef8a"], linewidths=0.9)
    outline.set_path_effects([effects.Stroke(linewidth=2.1, foreground="#25221d"), effects.Normal()])


def overlay(ax, indices, method):
    pixels = np.zeros((GRID * GRID, 4))
    pixels[indices] = colors.to_rgba(METHOD_COLORS[method], alpha=0.52)
    ax.imshow(pixels.reshape(GRID, GRID, 4), extent=EXTENT, interpolation="nearest")


def decision_label(ax, row, method):
    action = "Alarm" if row["alarm"] else "Clear"
    if 0 < abs(row["score"]-row["threshold"]) < 1e-6:
        action += "*"
    ax.text(0.5, -0.045, f"{action}   {row['score']:+.5g} / {row['threshold']:+.5g}",
            transform=ax.transAxes, ha="center", va="top", fontsize=8,
            color=METHOD_COLORS[method], fontweight="medium")


def render_cases(dataset, manifest, selected, destination):
    count = len(GROUPS)
    fig = plt.figure(figsize=(14.3, 2.07 * count + 1.3), facecolor="#ffffff")
    grid = fig.add_gridspec(2 * count, 7, height_ratios=[0.26, 1] * count,
                           left=0.04, right=0.96, bottom=0.08, top=0.89,
                           hspace=0.30, wspace=0.13)
    titles = ("Original RGB · Vanilla", "Ground-truth contour", "Fourier residual",
              *(LABELS[method] for method in SELECTORS))
    labels = ("Vanilla", None, "Fourier", *SELECTORS)
    fig.text(0.04, 0.963, f"{DATASET_LABELS[dataset]} · Paired anomaly detection cases", fontsize=21,
             fontweight="bold", color="#2b2924")
    fig.text(0.04, 0.936,
             "Seeded cases · Decision, score / cutoff.  * Nonzero gap below 0.000001 rounded away. Alarm requires score strictly above cutoff.",
             fontsize=9, color="#4d4a42")
    upper = max((float(case["residual"].max()) for case in selected.values()), default=0)
    scale = colors.Normalize(vmin=0, vmax=upper or 1)
    cmap = "Oranges"

    for index, record in enumerate(manifest):
        header = fig.add_subplot(grid[2 * index, :])
        header.set_axis_off()
        qualifiers = f"n = {record['eligible']}"
        sample_id = record["sample_id"]
        if sample_id is not None:
            qualifier_m = record["qualifying_methods"].replace("|", ", ")
            qualifiers += f"  ·  {sample_id}  ·  {qualifier_m}"
            if record["reused"]:
                qualifiers += "  ·  repeat"
        else:
            qualifiers += "  ·  No eligible case"
        header.text(0, 0.58, f"{record['group']}. {record['criterion']}", ha="left", va="center",
                    fontsize=10.5, fontweight="bold", color="#2b2924")
        header.text(1, 0.58, qualifiers, ha="right", va="center", fontsize=8.5, color="#555148")
        if sample_id is None:
            continue

        case = selected[sample_id]
        axes = [fig.add_subplot(grid[2 * index + 1, column]) for column in range(7)]
        canvas = case["image"].resize((672, 672), Image.Resampling.BICUBIC)
        for column, (ax, title, method) in enumerate(zip(axes, titles, labels, strict=True)):
            if method == "Fourier":
                ax.imshow(case["residual"], cmap=cmap, norm=scale, extent=EXTENT, interpolation="nearest")
            else:
                ax.imshow(canvas, extent=EXTENT, interpolation="antialiased")
                if method in SELECTORS:
                    overlay(ax, case["selected"][method], method)
                if method is None or method in SELECTORS:
                    contour(ax, case["mask"])
            ax.set(xlim=(0, GRID), ylim=(GRID, 0))
            ax.set_axis_off()
            ax.set_title(title, fontsize=8.5, color=METHOD_COLORS.get(method, "#555148"), pad=3)
            if method is not None:
                decision_label(ax, case["predictions"][method], method)
            elif case["mask"] is None:
                ax.text(0.5, -0.045, "Normal", transform=ax.transAxes, ha="center", va="top",
                        fontsize=8, color="#555148")

    if selected:
        ax = fig.add_axes((0.042, 0.036, 0.24, 0.009))
        bar = fig.colorbar(ScalarMappable(norm=scale, cmap=cmap), cax=ax, orientation="horizontal")
        if upper == 0:
            bar.set_ticks([0])
        bar.ax.tick_params(labelsize=7, length=2)
        bar.set_label("Post-merger feature reconstruction RMS", fontsize=8, labelpad=1)
    fig.text(0.33, 0.040, "Photos use the 672 × 672 model geometry. Tinted cells show retained rows.",
             fontsize=8.5, color="#4d4a42")
    fig.text(0.33, 0.027, "The Fourier map shows channel RMS after zeroing discarded DCT coefficients.",
             fontsize=8.5, color="#4d4a42")
    try:
        for suffix in (".pdf", ".png"):
            fig.savefig(destination.with_suffix(suffix), dpi=180, facecolor=fig.get_facecolor())
    finally:
        plt.close(fig)


def write_manifest(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "resolved.json")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    root = Path(cfg["root"])
    datasets = read_joined(root / "joined.jsonl")
    dst = root / "cases"
    dst.mkdir(mode=0o700, exist_ok=True)
    manifest = []
    for dataset in DATASETS:
        samples = datasets[dataset]
        if not samples:
            manifest.extend(dict(run_id=cfg["run_id"], dataset=dataset, group=group,
                                 criterion=criterion, status="unavailable")
                            for group, criterion in enumerate(GROUPS, start=1))
            continue
        choices = select_cases(dataset, samples, cfg["run_id"], cfg["seed"])
        selections = raw_cases(cfg, dataset, samples, choices)
        render_cases(dataset, choices, selections, dst / f"05-cases-{dataset}")
        manifest.extend(choices)
    public = HERE / "results"
    public.mkdir(exist_ok=True)
    write_manifest(public / "case_manifest.csv", manifest)


if __name__ == "__main__":
    main()

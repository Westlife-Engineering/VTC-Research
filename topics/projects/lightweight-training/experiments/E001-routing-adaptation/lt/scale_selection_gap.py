"""DScale12c. Contrast the locked selection with the first fixed endpoint on each path."""
from collections import defaultdict
import argparse
import csv
import math
from pathlib import Path

from .locks import digest
from .score_io import check

SOURCE = "c680194ca0df1bc6b2824513759309a931b5c57a6ca416b7f5205397e7f9d0c0"
FIRST = {"3":576, "4":576, "5":1056, "7":576, "8":576, "9":672}
LOSSES = ("train_ce", "select_ce", "recheck_ce", "recheck_vis_ce", "recheck_type_ce", "recheck_loc_ce")
COUNTS = ("events", "questions", "nonzero_lr", "objects", "images", "qids",
          "recheck_visible_singles", "recheck_visible_vis_alarm", "recheck_normal_vis_alarm",
          "recheck_invisible_vis_alarm")


def contrast(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = row["study"], row["arch"], row["mode"]
        step = int(row["step"])
        check(step not in groups[key], "duplicate path and step")
        groups[key][step] = row
    for (study, arch, mode), ends in sorted(groups.items()):
        fixed = FIRST[study]
        check(fixed in ends and ends[fixed]["recheck_status"] == "fixed", "unavailable fixed step")
        choices = [t for t, x in ends.items() if int(x["selected"]) == 1]
        check(len(choices) == 1, "expected a frozen selection")
        selected = choices[0]
        anchor, chosen = ends[fixed], ends[selected]
        check(chosen["recheck_status"] in {"parent", "fixed", "chosen"}, "unavailable selection")
        for row in (anchor, chosen):
            check([int(row["recheck_"+k]) for k in ("n","visible","normal","invisible")]
                  == [576,288,144,144], "unexpected recheck denominators")
            check(all(math.isfinite(float(row[k])) for k in LOSSES), "invalid endpoint")
        check(float(chosen["select_ce"]) <= float(anchor["select_ce"]), "selection inconsistent")
        check((fixed == selected) == (anchor["checkpoint_sha256"] == chosen["checkpoint_sha256"]),
              "checkpoint identity")
        out = dict(study=study, arch=arch, mode=mode, fixed=fixed, selected=selected,
                   direction="same" if fixed == selected else "earlier" if selected < fixed else "later",
                   fixed_sha256=anchor["checkpoint_sha256"], selected_sha256=chosen["checkpoint_sha256"])
        for k in LOSSES + COUNTS:
            conv = float if k in LOSSES else int
            out[k+"_delta"] = conv(chosen[k]) - conv(anchor[k])
        yield out


def plot(path, rows):
    """Fixed scales, aligned path order and accessible labels for the DScale12c comparison."""
    from html import escape
    data = [r for r in rows if r["direction"] != "same"]
    data.sort(key=lambda r: (r["recheck_ce_delta"], r["study"], r["arch"], r["mode"]))
    n = len(data)
    check(n == 39, "unexpected selection count")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 542" width="1180" height="542">',
           '<title>Held-out outcomes after selecting a checkpoint by validation loss</title>',
           f'<desc>Source SHA-256 {SOURCE}. Each column is the same path across all five measures.</desc>',
           '<rect width="1180" height="542" fill="#fbfbf8"/>',
           '<g font-family="DejaVu Sans, sans-serif">']
    def label(x, y, text, size=15, color="#213448", bold=False, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(text)}</text>')
    def rect(x, y, w, h, color, tooltip=""):
        title = f"<title>{escape(tooltip)}</title>" if tooltip else ""
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{color}">{title}</rect>')
    label(36, 35, "E001     /     REAL-IAD     /     CHECKPOINT SELECTION", 14, "#46667a", True)
    label(36, 78, "Lower validation loss can come with fewer correct answers", 29, bold=True)
    label(36, 109, "39 of 40 paths changed checkpoint. Each column tracks one path, ordered by the change in held-out loss.", 17)
    palette = ("#147c78", "#c7cfd3", "#cc663b")
    for x, color, text in zip((36, 186, 332), palette, ("Improved", "Tied", "Worsened")):
        rect(x, 134, 15, 15, color)
        label(x+23, 147, text)
    label(1138, 147, "Paths per outcome", 15, anchor="end")
    metrics = [("ce", "Mean answer loss", "576 items", -1),
               ("visible_singles", "All three correct", "288 visible defects", 1),
               ("visible_vis_alarm", "Defect recall", "288 visible defects", 1),
               ("normal_vis_alarm", "False alarms", "144 normal items", -1),
               ("invisible_vis_alarm", "False alarms", "144 hidden defects", -1)]
    for i, (key, name, denom, sign) in enumerate(metrics):
        y = 169 + 56*i
        label(36, y+16, name, 17, bold=True)
        label(36, y+36, denom, 14, "#506679")
        counts = [0, 0, 0]
        for j, row in enumerate(data):
            value = row["recheck_"+key+"_delta"]
            index = 0 if value*sign > 0 else 2 if value*sign < 0 else 1
            counts[index] += 1
            info = f'DScale{row["study"]} {row["arch"]} {row["mode"]} | {row["fixed"]} to {row["selected"]} | {key} {value:+.4g}'
            rect(242+19*j, y, 16, 40, palette[index], info)
        for j, (count, color) in enumerate(zip(counts, ("#11635f", "#4c6072", "#a94422"))):
            label(1018+j*51, y+27, str(count), 20, color, True, "middle")
    lower = [r for r in data if r["recheck_ce_delta"] < 0]
    trade = sum(r["recheck_visible_singles_delta"] < 0 for r in lower)
    label(36, 476, f"Of {len(lower)} paths with lower held-out loss, {trade} answered fewer visible-defect triplets correctly.", 20, bold=True)
    label(36, 512, "Selected vs. first fixed checkpoint within each path. Shared data and parent weights. Colors show direction only.", 16)
    svg.append("</g></svg>")
    with path.open("x") as f:
        f.write("\n".join(svg)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]/"results"/"scale_endpoints.csv"
    check(digest(source) == SOURCE, "unexpected DScale12 table")
    with source.open() as f:
        rows = list(contrast(csv.DictReader(f)))
    check(len(rows) == 40, "expected six studies with 40 paths")
    with args.out.open("x") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(digest(args.out))
    if args.plot:
        plot(args.plot, rows)
        print(digest(args.plot))
    for direction in ("earlier", "same", "later", "changed"):
        subset = [r for r in rows if (r["direction"] != "same" if direction == "changed"
                                       else r["direction"] == direction)]
        print(direction, len(subset), "lower / equal / higher")
        for k in ("recheck_ce",) + COUNTS[-4:]:
            y = [r[k+"_delta"] for r in subset]
            print(k, sum(v < 0 for v in y), y.count(0), sum(v > 0 for v in y))


if __name__ == "__main__":
    main()

"""DScale12b. Plot each branch's first fixed recheck minus its own fork, on CPU."""
import argparse
from html import escape
from math import isfinite
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from . import scale_endpoints as ep
from .locks import digest
from .score_io import check

MAIN = ("m512", "t320")
PANELS = ((3, MAIN), (4, MAIN), (5, MAIN), (7, MAIN), (8, MAIN), (8, ("m128", "m1536")), (9, MAIN))
NETS = dict(m512="MLP-512", t320="Transformer-320", m128="MLP-128", m1536="MLP-1536")
TOPICS = {3:"New images", 4:"New inputs", 5:"Longer runs", 7:"New questions", 8:"A7 rates", 9:"Mixed replay"}
LABELS = dict(replay="Replay", camera="Another view", new="New objects", newnormal="View + new normals",
              route_plus="Forward rotation", route_minus="Reverse rotation", support2="New reference", options="Reorder options",
              coarse_first="Replace visibility", coarse_last="Replace quadrant", factored="Two axes", reword="Reword",
              matched="Balanced replay", random="Matched margins")
HEADERS = ("Train CE ↓", "Held CE ↓", "All 3 ↑", "Recall ↑", "FP norm ↓", "FP invis ↓")
COUNTS = ("visible_singles", "visible_vis_alarm", "normal_vis_alarm", "invisible_vis_alarm")


def steps(study):
    return range(672, 1153, 96) if study == 5 else range(384, 673, 96)


def validate(row):
    study, t = row["study"], row["step"]
    fork, fixed = steps(study).start, ep.STUDIES[study][2]
    status = ("parent" if t == fork else "fixed" if t in fixed else
              "chosen" if row["selected"] == "1" else "not_scheduled")
    check(row["fork"] == fork and row["recheck_status"] == status
          and row["metric_mode"] == ep.canonical(study, row["arch"], row["mode"], t)[1]
          and re.fullmatch("[0-9a-f]{64}", row["checkpoint_sha256"]), "checkpoint or recheck role")
    check(float(row["lr"]) == (2e-4 if study == 8 and row["arch"] != "m1536" else 1e-4)
          and int(row["nonzero_lr"]) == t and int(row["events"]) == t*8
          and int(row["questions"]) == t*24, "training schedule or exposure")
    for prefix, n in (("train_",192), ("select_",576), ("recheck_",576)):
        if prefix == "recheck_" and status == "not_scheduled":
            check(all(row[prefix+k] == "" for k in ep.METRICS), "unscheduled reading")
            continue
        check([int(row[prefix+k]) for k in ep.METRICS[:4]] == [n,n//2,n//4,n//4], "panel sizes")
        ce = float(row[prefix+"ce"])
        v, tp, fp, ip = [int(row[prefix+k]) for k in COUNTS]
        check(isfinite(ce) and ce >= 0 and 0 <= v <= tp <= n//2 and 0 <= fp <= n//4
              and 0 <= ip <= n//4, "CE or alarm counts")


def extract(rows):
    """Validate the full export before reducing it to 40 within-branch differences."""
    studies = {s:[] for s in ep.STUDIES}
    expected = {(s,a,m,t) for s,nets in PANELS for a in nets for m in ep.STUDIES[s][1] for t in steps(s)}
    records, exposure, sources = {}, {}, {}
    for raw in rows:
        row = dict(raw, study=int(raw["study"]), step=int(raw["step"]), fork=int(raw["fork"]),
                   full_step_s=float(raw["full_step_s"]))
        s, a, m, t = key = row["study"], row["arch"], row["mode"], row["step"]
        check(key in expected and key not in records, "unexpected or duplicate endpoint")
        validate(row)
        amounts = tuple(row[k] for k in ep.scale_account.FIELDS)
        check(exposure.setdefault((s,m,t), amounts) == amounts, "different training coverage by network")
        # The DScale5 parent is also DScale3-new at 672. DScale8 starts from A7.
        owner = (3 if s == 5 else "A7" if s == 8 else "A6") if t == row["fork"] else s
        origin = owner, a, row["metric_mode"], t
        check(sources.setdefault(row["checkpoint_sha256"], origin) == origin, "unrelated weight reuse")
        studies[s].append(row)
        records[key] = row
    check(records.keys() == expected, "incomplete DScale12 grid")
    ep.merge(studies)  # Also check that a repeated origin has identical weights, coverage and readings.
    result = {}
    for s, nets in PANELS:
        for a in nets:
            for m in ep.STUDIES[s][1]:
                base = records[s,a,m,steps(s).start]
                end = records[s,a,m,ep.STUDIES[s][2][0]]
                objects, images = [int(end[k])-int(base[k]) for k in ("objects","images")]
                check(0 <= objects <= images <= int(end["events"])-int(base["events"]), "coverage delta")
                changes = [float(end[k])-float(base[k]) for k in ("train_ce","recheck_ce")]
                changes.extend(int(end["recheck_"+k])-int(base["recheck_"+k]) for k in COUNTS)
                result[s,a,m] = (objects, images, changes)
    return result


def render(items, sha):
    title = "Do additional updates help on unseen objects?"
    height = 116 + sum(76+36*len(ep.STUDIES[s][1]) for s,_ in PANELS) + 92
    ink, muted, good, bad = "#162e46", "#475f72", "#006d61", "#a74016"
    z = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1460" height="{height}" '
         f'viewBox="0 0 1460 {height}" role="img" aria-labelledby="title desc" xml:lang="en">',
         f'<title id="title">{title}</title>',
         '<desc id="desc">First fixed evaluation minus the starting checkpoint of each branch. '
         'Arrows indicate the favourable direction. Four right columns are changes in counts. '
         f'Source SHA-256 {sha}</desc>',
         '<g font-family="Arial,Microsoft YaHei,PingFang SC,Noto Sans CJK SC,sans-serif">']

    def rect(x, y, w, h, color, alpha=1):
        z.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}" opacity="{alpha}"/>')

    def text(x, y, value, size=16, color=ink, anchor="middle", bold=False):
        z.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                 f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(str(value))}</text>')

    rect(0, 0, 1460, height, "#ffffff")
    text(26, 39, title, 29, ink, "start", True)
    text(1432, 36, "Real-IAD    /    E001    /    DScale12b", 18, muted, "end", True)
    text(28, 72, "First fixed evaluation minus the starting checkpoint. Compare within each study and network.", 18, ink, "start")
    text(28, 100, "Train CE uses 192 fixed objects. Held CE uses 576 others, with 288 visible defects, 144 normal and 144 hidden.", 17, muted, "start")
    text(1240, 73, "Better", 17, good, "middle", True)
    text(1370, 73, "Worse", 17, bad, "middle", True)
    text(1305, 99, "Arrows show desired direction", 15, muted)
    y = 116
    for s, nets in PANELS:
        _, arms, fixed = ep.STUDIES[s]
        start, end = steps(s).start, fixed[0]
        peak = max(abs(v) for (study, _, _), (_, _, values) in items.items() if study == s for v in values[:2]) or 1
        rect(20, y, 1420, 34, "#e7eff6")
        text(31, y+23, f"DScale{s}  ·  {TOPICS[s]}", 18, ink, "start", True)
        text(354, y+23, f"{start} → {end}", 17, muted, "end")
        text(31, y+57, f"+{(end-start)*8:,} views / +{(end-start)*24:,} QA", 14, muted, "start")
        text(244, y+57, "+Objects", 14, muted)
        text(322, y+57, "+Images", 14, muted)
        for i, m in enumerate(arms):
            top = y+64+36*i
            if i%2 == 0:
                rect(20, top, 1420, 36, "#f5f8fa")
            objects, images, _ = items[s,nets[0],m]
            text(31, top+24, LABELS[m], 17, ink, "start")
            text(244, top+24, f"{objects:,}", 17)
            text(322, top+24, f"{images:,}", 17)
        for left, a in zip((368,904), nets):
            rate = "2e-4" if s == 8 and a != "m1536" else "1e-4"
            text(left+268, y+23, f"{NETS[a]}    ·    {rate}", 18, ink, "middle", True)
            rect(left, y, 1, 64+36*len(arms), "#cbd7e0")
            centers = (53, 153, 245, 320, 393, 483)
            for x, label in zip(centers, HEADERS):
                text(left+x, y+57, label, 15, muted)
            for i, m in enumerate(arms):
                top = y+64+36*i
                for j, (offset, v) in enumerate(zip(centers, items[s,a,m][2])):
                    x = left+offset
                    color = muted if not v else good if (v>0) == (j in (2,3)) else bad
                    if j < 2:
                        dx = v / peak * 44
                        rect(x-44, top+29, 88, 1, "#d4dfe5")
                        rect(x, top+26, 1, 7, muted)
                        rect(x+min(0,dx), top+28, abs(dx), 4, color)
                        label = f"{v:+.4f}" if v else "0"
                        if v and abs(v) < .00005:
                            label = f"{v:+.1e}"
                        text(x, top+21, label.replace("-", "−"), 17, color, bold=True)
                    else:
                        text(x, top+24, f"{v:+d}".replace("-", "−") if v else "0", 18, color, bold=True)
        y += 76+36*len(arms)
    text(28, y+15, "Bars mark CE changes on a common scale per study. All 3 and Recall count visible objects. FP counts false alarms on normal or hidden cases.", 16, ink, "start")
    text(28, y+42, "Views and answers include repeats. Added objects and images are unique. DScale5 continues the DScale3 new-object run at step 672.", 16, muted, "start")
    text(28, y+69, "One training seed and shared development data. A single interval cannot establish convergence.", 16, muted, "start")
    text(1430, y+69, f"scale_endpoints.csv    /    SHA-256  {sha[:16]}…", 14, muted, "end")
    z.append("</g></svg>")
    body = "\n".join(z)
    ET.fromstring(body)
    return body


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    check(digest(args.source) == args.sha256, "wrong DScale12 SHA-256")
    body = render(extract(ep.table(args.source)), args.sha256)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(body)
    print(args.out, digest(args.out))


if __name__ == "__main__":
    main()

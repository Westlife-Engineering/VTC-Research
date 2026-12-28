"""A13. Each pair holds the Adapter fixed and changes the deployed route."""
import argparse
import csv
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

from .locks import digest
from .score_io import check, unique_keys

NETS = {"m512": "MLP-512", "t320": "Transformer-320"}
ROUTES = ("wide", "div")
# Native counts except strict attribute ranks and the mean menu loss.
COLS = (
    ("ce", "all", 384, "Menu CE", "384 items", False),
    ("singles", "visible", 192, "All three", "192 visible", True),
    ("joint_strict", "visible", 192, "Attributes", "192 visible", True),
    ("vis_alarm", "visible", 192, "Detected", "192 visible", True),
    ("vis_alarm", "normal", 96, "False alarms", "96 normal", False),
    ("vis_alarm", "invisible", 96, "False alarms", "96 hidden", False),
)


def arms(blend):
    yield "shared", "start", 0
    for m in ("base", "slow"):
        for t in (*ROUTES, "mean") if blend else ROUTES:
            yield t, m, 192


def extract(rows, blend):
    cols = {(m, s): (i, n) for i, (m, s, n, *_) in enumerate(COLS)}
    expected = {(a, t, m, k, r, i) for a in NETS for t, m, k in arms(blend)
                for r in ROUTES for i in range(len(COLS))}
    records = {}
    for row in rows:
        field = row["metric"], row["subset"]
        if row["panel"] != "pooled" or field not in cols:
            continue
        i, n = cols[field]
        key = (row["arch"], row["train"], row["mode"], int(row["step"]), row["route"], i)
        check(key in expected and key not in records, "duplicate or unexpected endpoint")
        check((int(row["n"]), int(row["k"]), int(row["products"]), int(row["draws"])) ==
              (n, 16, 24, 2000), "changed budget or group")
        v = float(row["value"])
        check(math.isfinite(v) and v >= 0, "invalid score")
        if i:
            c = int(row["count"])
            check(0 <= c <= n and abs(v - c/n) < 1e-12, "wrong denominator")
            v = c
        else:
            check(not row["count"], "unexpected CE count")
        records[key] = v
    check(expected == records.keys(), "incomplete A13 grid")
    return records


def load(d, sha, blend):
    p = d/"summary.json"
    check(digest(p) == sha, "score receipt")
    info = json.loads(p.read_bytes(), object_pairs_hook=unique_keys)
    path = d/"counts.csv"
    check(digest(path) == info["outputs"]["counts.csv"], "counts digest")
    with path.open(newline="") as f:
        return extract(csv.DictReader(f, strict=True), blend)


def merge(base, full):
    check(all(k in full and abs(v - full[k]) < 1e-12 for k, v in base.items()),
          "shared deployment changed")
    return full


def render(data, blend, hashes):
    rows = list(arms(blend))
    block = 47 + 39*len(rows)
    h = 202 + 2*block + 90
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1520", height=str(h),
                      viewBox=f"0 0 1520 {h}", role="img")
    ET.SubElement(root, "title").text = "A13: training and deployment routes on the same 384 items"
    ET.SubElement(root, "desc").text = "Frozen development summaries. SHA256 " + ", ".join(hashes)
    g = ET.SubElement(root, "g", {"font-family": "DejaVu Sans, sans-serif"})
    ink, mid, wide, div = "#142e43", "#4c6275", "#006f70", "#704392"

    def tag(name, **attrs):
        return ET.SubElement(g, name, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def label(s, x, y, size, color=ink, anchor="start", bold=False):
        tag("text", x=x, y=y, font_size=size, fill=color, text_anchor=anchor,
            font_weight="bold" if bold else "normal").text = str(s)

    tag("rect", x=0, y=0, width=1520, height=h, fill="white")
    label("A13   |   What changes when the same adapter runs on two routes?", 30, 45, 27, bold=True)
    label("Real-IAD development groups 1 + 2    /    16 query and 16 reference visual tokens    /    384 shared items", 30, 77, 17, mid)
    label("wide  ●", 1183, 77, 18, wide, bold=True)
    label("DIV  ◆", 1310, 77, 18, div, bold=True)
    label("Trained on", 30, 129, 16, bold=True)
    label("Specialist LR", 148, 129, 15, bold=True)
    bounds = []
    for j, (_, _, _, title, denom, good) in enumerate(COLS):
        scores = [v for k, v in data.items() if k[-1] == j]
        step = .05 if j == 0 else 10
        lo = max(0, math.floor(min(scores)/step)*step)
        hi = max(lo+step, math.ceil(max(scores)/step)*step)
        x = 280 + 204*j
        label(title + (" ↑" if good else " ↓"), x+95, 117, 17, ink, "middle", True)
        label(denom, x+95, 139, 14, mid, "middle")
        fmt = ".2f" if not j else ".0f"
        label(format(lo, fmt), x+48, 164, 12, mid, "middle")
        label(format(hi, fmt), x+142, 164, 12, mid, "middle")
        bounds.append((lo, hi))
    for i, (a, name) in enumerate(NETS.items()):
        top = 181 + i*block
        tag("rect", x=20, y=top, width=1480, height=34, rx=5, fill="#e5eef5")
        label(name, 30, top+24, 19, bold=True)
        for index, (t, m, k) in enumerate(rows):
            y = top + 57 + index*39
            if m != "slow":
                tag("rect", x=20, y=y-18, width=1480, height=38,
                    fill="#f0f3f6" if not k else "#f4f8fa")
            name = {"shared":"Shared", "wide":"wide", "div":"DIV", "mean":"Midpoint"}[t]
            label(name, 30, y+6, 16, bold=not k)
            label({"start":"—", "base":"1e−4", "slow":"5e−5"}[m], 165, y+6, 16, mid)
            for j, (lo, hi) in enumerate(bounds):
                x = 280 + j*204
                w, d = [data[a, t, m, k, r, j] for r in ROUTES]
                u, v = [x+48+94*(q-lo)/(hi-lo) for q in (w, d)]
                tag("line", x1=x+48, x2=x+142, y1=y, y2=y, stroke="#d1dae2", stroke_width=1)
                tag("line", x1=u, x2=v, y1=y-3, y2=y+3, stroke="#8397aa", stroke_width=2.3)
                tag("circle", cx=u, cy=y-3, r=5, fill=wide, stroke="white", stroke_width=1)
                tag("path", d=f"M{v},{y-3}l6,6 -6,6 -6,-6Z", fill=div, stroke="white", stroke_width=1)
                fmt = ".3f" if not j else "d"
                label(format(w, fmt), x+37, y+5, 14, wide, "end", True)
                label(format(d, fmt), x+153, y+5, 14, div, "start", True)
    label("Teal number and circle = wide deployment.   Purple number and diamond = DIV deployment.   Each column has its own scale.", 30, h-72, 15, mid)
    label("Attributes = strict wins on both type and location after removing null answers.   Hidden defects are outside the current view.", 30, h-46, 15, mid)
    message = "A midpoint averages two separately trained adapters." if blend else "Each specialist uses 192 additional updates."
    label(message + "   Arrows indicate the preferred direction. See paired product intervals in the report.", 30, h-20, 15, mid)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--blend", type=Path)
    ap.add_argument("--blend-sha")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    check(bool(a.blend) == bool(a.blend_sha) and a.out.suffix == ".svg", "blend input and output")
    records = load(a.source, a.sha256, False)
    hashes = [a.sha256]
    if a.blend:
        records = merge(records, load(a.blend, a.blend_sha, True))
        hashes.append(a.blend_sha)
    data = render(records, bool(a.blend), hashes)
    ET.fromstring(data)
    with a.out.open("xb") as f:
        f.write(data)
    print(a.out, digest(a.out))


if __name__ == "__main__":
    main()

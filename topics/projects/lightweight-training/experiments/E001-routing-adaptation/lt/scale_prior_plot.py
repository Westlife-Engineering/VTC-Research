"""Render DScale3p held-out visibility margins from the audited product aggregates."""
import argparse
from html import escape
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .fit_plot import BLUE, ORANGE, DARK, MUTED, LINE, NAMES, table
from .locks import digest
from .score_io import check

NETS = ("m512", "t320")
PLOTS = (("new_minus_camera_change",), ("new_change", "camera_change"),
         ("camera_minus_replay_change",))
LABELS = {"new_minus_camera_change": "New vs view", "new_change": "New", "camera_change": "View",
          "camera_minus_replay_change": "View vs replay"}
COLOURS = (BLUE, ORANGE)


def extract(products, effects):
    def main_panel(r):
        return r["state"] == "all" and r["outcome"] == "margin"

    results = {}
    common = None
    for net in NETS:
        points = [r for r in products if main_panel(r) and r["arch"] == net]
        ids = [r["product"] for r in points]
        check(len(set(ids)) == len(ids) == 24 and all(int(r["n"]) == 24 for r in points),
              "expected all 24 products with 24 objects each")
        x = np.array([float(r["delta_last"]) for r in points])
        check(np.isfinite(x).all() and np.ptp(x) > 0 and max(abs(x)) <= .67, "training mix")
        check(common is None or common == dict(zip(ids, x)), "disagreement in product mix")
        common = dict(zip(ids, x))
        for name in (*PLOTS[0], *PLOTS[1], *PLOTS[2]):
            row = [r for r in effects if main_panel(r) and r["arch"] == net and r["contrast"] == name]
            check(len(row) == 1 and int(row[0]["products"]) == 24, "effect coverage")
            y = np.array([float(r[name]) for r in points])
            check(np.isfinite(y).all() and np.ptp(y) > 0 and min(y) >= -2.1 and max(y) <= 2.9,
                  "held-out scores outside axes")
            slope, r0 = float(row[0]["slope"]), float(row[0]["pearson"])
            b = float(y.mean()) - slope * float(x.mean())
            check(abs(np.corrcoef(x, y)[0, 1]-r0) < 1e-9 and
                  abs(np.polyfit(x, y, 1)[0]-slope) < 1e-9, "inconsistent fitted values")
            results[net, name] = (list(zip(ids, x, y)), slope, b, r0)
        for r in points:
            for key, left, right in ((PLOTS[0][0], "new_change", "camera_change"),
                                     (PLOTS[2][0], "camera_change", "replay_change")):
                check(abs(float(r[key])-float(r[left])+float(r[right])) < 1e-10, "contrast identity")
    return results


def render(items):
    z = ['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="832" viewBox="0 0 1280 832"'
         ' role="img" aria-labelledby="heading description">',
         '<title id="heading">DScale3p | Product mix and held-out visibility</title>',
         '<desc id="description">Each dot is one product. Both the new-object arm and the '
         'alternate-view arm contribute to the association. The comparison of view and replay '
         'has a near-zero slope. Scores are Yes minus No, not probabilities.</desc>',
         '<rect width="1280" height="832" fill="#f8fafb"/><g font-family="DejaVu Sans,sans-serif">']

    def text(x, y, s, size=14, c=DARK, anchor="start", bold=False):
        z.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" fill="{c}" '
                 f'font-size="{size}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>')

    def line(x, y, u, v, c=LINE, w=1):
        z.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" '
                 f'stroke="{c}" stroke-width="{w}"/>')

    text(26, 39, "Do models follow the training mix of each product?", 26, bold=True)
    text(1253, 37, "DScale3p    /    Real-IAD", 16, MUTED, "end", True)
    text(26, 70, "x   New minus view, share of visible defects in the last 768 training examples (percentage points)", 16)
    text(26, 95, "y   Change in held-out Yes − No logit margin between updates 576 and 672", 16)
    titles = ("New minus view", "Two contributions", "View minus replay")
    for col, header in enumerate(titles):
        text(229 + col * 413, 130, header, 18, DARK, "middle", True)
    for row, net in enumerate(NETS):
        y = 147 + 290 * row
        z.append(f'<rect x="22" y="{y}" width="1236" height="278" rx="9" fill="white"/>')
        for col, names in enumerate(PLOTS):
            left, top = 63 + 413 * col, y + 47
            def px(v):
                return left + 356 * (v + .68) / 1.36
            def py(v):
                return top + 194 * (3-v) / 5.2
            if col == 0:
                text(left-23, y+27, NAMES[net], 16, bold=True)
            for v in range(-60, 61, 30):
                xx = px(v/100)
                line(xx, top, xx, top+194, LINE if v else MUTED, 1 if v else 1.3)
                text(xx, top+216, v, 13, MUTED, "middle")
            for v in range(-2, 4):
                line(left, py(v), left+356, py(v), LINE if v else MUTED, 1 if v else 1.3)
                text(left-9, py(v)+4, v, 13, MUTED, "end")
            for index, name in enumerate(names):
                data, m, b, r = items[net, name]
                colour = COLOURS[index] if col == 1 else (BLUE if col == 0 else "#5f6598")
                if col == 1:
                    text(left+183*index, y+27, f"{LABELS[name]}   r = {r:+.3f}", 15, colour, bold=True)
                else:
                    text(left+356, y+27, f"r = {r:+.3f}", 16, colour, "end", True)
                low, high = min(t[1] for t in data), max(t[1] for t in data)
                line(px(low), py(m*low+b), px(high), py(m*high+b), colour, 2.3)
                for product, xval, yval in data:
                    label = escape(f"{product} | {LABELS[name]} | x {100*xval:+.1f} pp, y {yval:+.3f}")
                    z.append(f'<circle cx="{px(xval):.2f}" cy="{py(yval):.2f}" r="4.7" '
                             f'fill="{colour}" fill-opacity="0.82" stroke="white" stroke-width="1">'
                             f'<title>{label}</title></circle>')
    text(26, 750, "New uses new objects. View uses a new camera on earlier objects. Replay repeats the original images.", 15)
    text(26, 779, "Each point covers 24 held-out objects of one product. The last panel compares two arms with the same product and label mix.", 15)
    text(26, 808, "Lines use equally weighted products. Same 576 objects in all comparisons, one training seed. Associations do not establish causality.", 15, MUTED)
    z.append("</g></svg>")
    svg = "\n".join(z)
    ET.fromstring(svg)
    return svg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    check(digest(a.source/"summary.json") == a.sha256, "unexpected DScale3p evidence")
    body = render(extract(table(a.source, "products"), table(a.source, "effects")))
    with a.out.open("x") as f:
        f.write(body)
    print(digest(a.out))


if __name__ == "__main__":
    main()

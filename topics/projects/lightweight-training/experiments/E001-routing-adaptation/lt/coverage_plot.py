"""Draw distinct-photo counts using the full product/camera/route denominator."""
import argparse
from collections import Counter
from html import escape
from pathlib import Path
from xml.etree import ElementTree as ET

from .fit_plot import DARK, MUTED, table
from .locks import digest
from .score_io import check

GRID = (
    ("original",96,"768 objects"),
    ("repeat",384,"768 repeated four times"),
    ("original",384,"3,072 objects"),
    ("scale_replay",672,"Replay same image"),
    ("scale_new",672,"New object"),
    ("scale_camera",672,"New camera"),
    ("view_route_plus",672,"Change route, forward"),
    ("view_route_minus",672,"Change route, reverse"),
    ("large_camera",1152,"5,376 objects, more views"),
)
BINS = ("None","1","2","3–5","6–9","10+")
PALETTE = ("#922d16","#d86435","#f2ae76","#c8e0de","#5ca8aa","#11626f")


def distribution(row, cells):
    counts = Counter(int(r[k]) for r in cells for k in ("global","div","pool"))
    check(len(cells)==len({(r["category"],r["camera"]) for r in cells})==120
          and sum(k*v for k,v in counts.items())==int(row["routed_images"])
          and sum(int(r["images"]) for r in cells)==int(row["images"]), "population mismatch")
    b = [sum(v for k,v in counts.items() if lo <= k < hi)
         for lo,hi in zip((0,1,2,3,6,10),(1,2,3,6,10,float("inf")))]
    check([int(row[k]) for k in ("empty","one","two")]==b[:3]
          and sum(b)==360 and int(row["low"])==sum(b[:3]), "bin coverage")
    return b


def svg(summary,cells):
    z = ['<svg xmlns="http://www.w3.org/2000/svg" width="1230" height="654" viewBox="0 0 1230 654" '
         'role="img" aria-labelledby="title desc"><title id="title">Visible training coverage</title>'
         '<desc id="desc">Each colored bar counts 360 product, camera, and compression method '
         'combinations by the number of distinct visible-defect images.</desc>'
         '<rect width="1230" height="654" fill="#ffffff"/><g font-family="DejaVu Sans,sans-serif">']
    def text(x,y,s,size=16,c=DARK,anchor="start",bold=False):
        z.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" text-anchor="{anchor}" '
                 f'font-weight="{700 if bold else 400}">{escape(str(s))}</text>')
    text(28,42,"Visible defects in the training data",28,bold=True)
    text(28,72,"24 products × 5 cameras × 3 compression methods = 360 combinations per training path",17,MUTED)
    text(28,110,"Distinct photos per combination",16,bold=True)
    for j,(name,col) in enumerate(zip(BINS,PALETTE)):
        x = 349+112*j
        z.append(f'<rect x="{x}" y="94" width="24" height="18" rx="3" fill="{col}"/>')
        text(x+32,109,name)
    for x,s in [(304,"Steps"),(412,"Objects"),(514,"Photos"),(1194,"Below 3")]:
        text(x,152,s,14,MUTED,"end",True)
    text(28,152,"Training path",14,MUTED,bold=True)
    text(542,152,"Combinations by distinct photo count",14,MUTED,bold=True)
    for i,(arm,step,title) in enumerate(GRID):
        y = 169+43*i+14*(i>=3)+14*(i>=8)
        keep = lambda r:r["arm"]==arm and r["subset"]=="visible" and int(r["step"])==step
        r, = [v for v in summary if keep(v) and v["grid"]=="product_camera_route"]
        b = distribution(r,[v for v in cells if keep(v)])
        if i in (0,3,8):
            z.append(f'<path d="M28 {y-9}H1195" stroke="#d5e1e4"/>')
        text(28,y+21,title)
        for x,v in ((304,step),(412,r["objects"]),(514,r["images"]),(1194,r["low"])):
            text(x,y+21,f"{int(v):,}",16,DARK,"end",x==1194)
        x = 542
        for count,col,name in zip(b,PALETTE,BINS):
            width = count*1.52
            z.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="30" fill="{col}">'
                     f'<title>{title} · {name} photos · {count}/360 combinations</title></rect>')
            if count>=23:
                text(x+width/2,y+20,count,14,"white" if col in PALETTE[:2]+PALETTE[-1:] else DARK,
                     "middle",True)
            x += width
    text(28,610,"Object and photo counts refer to visible defects. Route changes can reuse an image under another method.",15,MUTED)
    text(28,634,"At 672 steps, each path adds 2,304 presentations to the 3,072-object start. Counts describe locked manifests.",15,MUTED)
    z.append("</g></svg>")
    raw = "\n".join(z)+"\n"
    ET.fromstring(raw)
    return raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    raw = svg(table(args.source,"coverage"),table(args.source,"by_cell"))
    with args.out.open("x") as f:
        f.write(raw)
    print(args.out,digest(args.out))


if __name__ == "__main__":
    main()

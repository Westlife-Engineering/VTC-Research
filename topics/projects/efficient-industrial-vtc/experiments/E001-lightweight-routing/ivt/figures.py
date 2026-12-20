"""Generate the E001 report figures from the checked-in tables alone."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

INK = "#102942"
TEXT = "#344C63"
FAINT = "#DCE5EC"
MUTED = "#537089"
BLUE = "#1667A6"
ORANGE = "#BD501F"
GREEN = "#087C73"
LABELS = {"uniform":"Uniform", "balanced":"Balanced", "norm":"Norm", "div":"DIV",
          "vs":"VisionSelector", "vs_fast":"VS, no bisection", "vs_mean":"VS, mean key",
          "AP192":"AP192", "P61-160510":"P61-160510", "merger-only":"Merger only"}
BASE = ("uniform", "balanced", "norm", "div", "vs")


def read(path, **filters):
    with path.open(encoding="utf-8", newline="") as source:
        return [r for r in csv.DictReader(source) if all(r[k] == value for k,value in filters.items())]


def records(path, **filters):
    rows = read(path, **filters)
    out = {r["arm"]:r for r in rows}
    assert rows and len(out) == len(rows)
    return out


def series(arms, data, keys, savings=False):
    vals = np.asarray([[float(data[a][key]) for key in keys] for a in arms])
    if savings:
        vals = 100 * (1-vals[:,[0,2,1]])
    assert np.isfinite(vals).all()
    return vals


def order(methods):
    return [f"{name}-{k}" for name in methods for k in (3,8)]


def begin(title, note, n, width=14.3):
    height = 2.92 + .413*n
    mpl.rcParams.update({"font.family":"DejaVu Sans", "axes.unicode_minus":True,
                         "font.size":10, "savefig.dpi":144})
    fig = plt.figure(figsize=(width,height), facecolor="white")
    def line(y):
        return 1-y/height
    fig.text(.035, line(.38), title, ha="left", va="center", fontsize=17.5, fontweight=700, color=INK)
    fig.text(.035, line(.755), note, ha="left", va="center", fontsize=10.2, color=TEXT)
    fig.add_artist(Line2D([.035,.965],[line(.982)]*2, color=FAINT,lw=1.1,transform=fig.transFigure))
    return fig, line


def stripes(ax, arms):
    for i in range(0,len(arms),2):
        if i % 4 == 0:
            ax.axhspan(i-.5,i+1.5,facecolor="#F2F6F9",lw=0,zorder=0)
        elif i:
            ax.axhline(i-.5,color=FAINT,lw=.75,zorder=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_ylim(len(arms)-.5,-.5)
    ax.set_yticks([])


def markers(arm):
    return (BLUE, "o") if arm.endswith("-3") else (ORANGE,"D")


def names_panel(fig, bounds, arms):
    ax = fig.add_axes(bounds)
    ax.set_xlim(0,1)
    ax.set_xticks([])
    stripes(ax,arms)
    for x,label in ((.03,"Method"),(.83,"K")):
        ax.text(x, 1+.298/(bounds[3]*fig.get_figheight()), label, transform=ax.transAxes, color=INK, fontsize=10.5,
                ha="left",va="center",fontweight=700)
    for i, arm in enumerate(arms):
        method = arm.rsplit("-",1)[0]
        color, marker = markers(arm)
        if i % 2 == 0:
            ax.text(.03,i+.5,LABELS[method],ha="left",va="center",fontsize=10.2,
                    weight=600,color=TEXT)
        ax.plot([.745],[i], marker=marker, markersize=5, color=color, lw=0)
        ax.text(.943,i,"192" if arm.endswith("-3") else "72",va="center",ha="right",
                color=color,fontsize=10.2,weight=700)


def forest(fig, rect, arms, title, units, values, rule=None, limits=None):
    ax = fig.add_axes(rect)
    stripes(ax, arms)
    height = rect[3]*fig.get_figheight()
    ax.text(.035,1+.395/height,title,transform=ax.transAxes,va="center",ha="left",
            fontsize=10.5,color=INK,weight=700)
    ax.text(.035,1+.161/height,units,transform=ax.transAxes,va="center",ha="left",fontsize=8.7,color=MUTED)
    low = min(0,limits[0],rule if rule is not None else 0)
    high = max(0,limits[1],rule if rule is not None else 0)
    span = max(high-low, 1.)
    low,high = low-span*.07,high+span*.07
    ax.set_xlim(low,high+span*.362)
    ticks = MaxNLocator(nbins=4,steps=[1,2,2.5,5,10]).tick_values(low, high)
    ax.set_xticks([v for v in ticks if low <= v <= high])
    ax.tick_params(axis="x",length=0,pad=7,labelsize=8.7,colors=MUTED)
    ax.grid(axis="x",color=FAINT,lw=.7,zorder=1)
    ax.axvline(0,color="#73899D",lw=1.1,zorder=2)
    if rule is not None:
        ax.axvline(rule,color=GREEN,lw=1.25,zorder=2,linestyle=(0,(3,2)))
    for i,(arm,(a,b,c)) in enumerate(zip(arms,values,strict=True)):
        color,marker = markers(arm)
        ax.plot([b,c],[i,i],color=color,lw=1.9,zorder=3,solid_capstyle="round")
        ax.plot([a],[i],marker=marker,markersize=6.4,markeredgecolor="white",
                markeredgewidth=.78,color=color,lw=0,zorder=5)
        ax.text(.962,i,fmt(a),ha="right",va="center",fontsize=9.2,
                transform=ax.get_yaxis_transform(),color=color,weight=600)


def fmt(number):
    return "0.0" if abs(number)<.05 else f"{number:+.1f}".replace("-","−")


def panels(path, title, note, footer, arms, specs):
    fig,y = begin(title,note,len(arms))
    bottom, top = .86/fig.get_figheight(),y(1.61)
    names_panel(fig,[.035,bottom,.19,top-bottom],arms)
    space = .740/len(specs)
    for i, spec in enumerate(specs):
        values = np.concatenate([s[2] for s in specs if s[1] == spec[1]])
        limits = values.min(), values.max()
        forest(fig,[.225 + i*space,bottom,space-.003,top-bottom],arms,*spec,limits=limits)
    fig.text(.035, .268/fig.get_figheight(), footer, ha="left",va="center",color=MUTED,fontsize=9.4)
    fig.savefig(path, metadata={"Software":"E001 • ivt.figures"})
    plt.close(fig)


def quality(root, out):
    arms = order(BASE)
    rows = []
    for label, endpoint in (("Seven-task mean","Average"),("Defect location","Defect Localization"),
                            ("Object analysis","Object Analysis"),("All answers correct","All Questions Correct")):
        table = records(root/"qa/contrasts.csv", projection="last",ref_projection="last",
                        ref="full",endpoint=endpoint)
        assert len(table) == 10
        rows.append((label,"Change in percentage points",
                     series(arms,table,("delta_pp","lo_pp","hi_pp"))))
    panels(out/"quality.png", "How compression changes industrial question answering",
           "MMAD  /  8,366 query images, 39,670 questions  /  Last-position projection  /  Candidate minus Full",
           "Each reference keeps 576 rows. K counts query rows. The first three panels average sources equally. The last panel pools images. Bars show 95% paired intervals.",
           arms, rows)


def deployment(root, out):
    arms = order(BASE)
    times = records(root/"timing/timing.csv",dataset="public",fixed="0",projection="last")
    table = records(root/"subset/paired-quality.csv", projection="last")
    for arm in arms:
        assert int(times[arm]["requests_per_arm"]) == 1472 and int(table[arm]["n"]) == 736
    panels(out/"paired.png", "Answer quality and elapsed time on the same questions",
           "MMAD timing subset  /  152 query images, 736 questions  /  Last position, B1, greedy generation  /  RTX 3090, paired Full per method",
           "Time saved = 100 × (1 − candidate / Full). Dashed lines mark the median and tail criteria. Positive values favour the candidate. Bars show 95% paired intervals.",
           arms, [
               ("Median time saved","Percent",series(arms,times,("ratio","ratio_lo","ratio_hi"),True),10),
               ("P95 time saved","Percent",series(arms,times,("tail_ratio","tail_lo","tail_hi"),True),-5),
               ("Seven-task mean","Change in percentage points",series(arms,table,("delta_pp","lo_pp","hi_pp")))])


def sensitivity(root, out):
    arms = order(BASE)
    specs = []
    for title, col, group in (("Last position","last","timing"),("All positions","all","timing"),
                              ("Last, implicit mask","last","attention")):
        table = records(root/group/"timing.csv",dataset="public",fixed="0",projection=col)
        specs.append((title,"Median time saved, percent",series(arms,table,("ratio","ratio_lo","ratio_hi"),True),10))
    panels(out/"timing.png", "Median time saved across readout and causal mask settings",
           "MMAD timing subset  /  736 questions in two orders  /  Each candidate uses a same-GPU Full  /  GPUs can differ across columns",
           "Positive values indicate less time per answer. Dashed lines mark 10% savings. Both arms run the full vision encoder. Bars show 95% paired intervals.",
           arms,specs)


def historical(root, out):
    arms = order((*BASE, "vs_fast","vs_mean","AP192","merger-only","P61-160510"))
    keys = ("ratio","ratio_lo","ratio_hi")
    specs = []
    for title, column, fixed in (("Last, one ID","last","1"), ("Last, eight IDs","last","8"),
                                 ("Last, natural answer","last","0"),("All, natural answer","all","0")):
        table = records(root/"timing/timing.csv", dataset="legacy",fixed=fixed,projection=column)
        specs.append((title,"Median time saved, %",series(arms,table,keys,True),10))
    panels(out/"historical.png", "Single-image engineering replay",
           "100 E006 images  /  Binary question  /  576 original visual rows  /  The final three methods use a normal reference bank",
           "The dashed line marks 10% savings. Bars show 95% paired intervals. Natural generation ends at EOS or 32 IDs. Measurements exclude image decoding.",
           arms,specs)


def render(root, out):
    out.mkdir(parents=True,exist_ok=False)
    for plot in (quality,deployment,sensitivity,historical):
        plot(root,out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    render(args.root,args.out)

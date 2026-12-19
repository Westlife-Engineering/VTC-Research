"""Render compact report figures solely from the exported measurement tables."""
import os
import sys
import csv
from math import ceil, floor

sys.path.append(os.environ["R"]+"/expert/isolated")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FuncFormatter
import numpy as np

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.right":False,
    "axes.spines.left":False, "axes.spines.top":False,"axes.spines.bottom":False,
    "xtick.color":"#445768","ytick.color":"#142c40","axes.labelcolor":"#445768",
    "axes.grid":False,"figure.dpi":115,"savefig.dpi":160})
DARK="#102d41"
MUTED="#4d6678"
TEAL="#00766e"
BROWN="#b0491b"


def read(folder,filename):
    with (folder/filename).open() as f:
        return list(csv.DictReader(f))


def frame(names,title,subtitle,xlabel):
    fig,ax=plt.subplots(figsize=(11.1,4.55))
    fig.subplots_adjust(left=.185,right=.955,bottom=.165,top=.736)
    fig.text(.035,.935,title,fontsize=16.2,va="top",fontweight="bold",color=DARK)
    fig.text(.035,.840,subtitle,fontsize=10.4,va="top",color=MUTED)
    ax.set_yticks(np.arange(len(names)),names,fontweight="bold")
    ax.set_ylim(len(names)-.48,-.53)
    ax.tick_params(axis="both",length=0,pad=8)
    ax.grid(axis="x",linewidth=.7,color="#dce5e9",zorder=-2)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel,labelpad=8,fontsize=10.2)
    for y in [0.5,1.5,2.5]:
        ax.axhline(y,color="#e6ebef",lw=.65,zorder=0)
    return fig,ax


def speed(folder):
    rows=read(folder,"decision.csv")
    names=("P61-160510","P61-36231","P53-72463","P24b")
    results={r["method"]:r for r in rows}
    missing={r["method"] for r in read(folder,"coverage.csv")
             if r["stage"]=="main" and r["fixed"]=="0" and r["status"]=="exhausted"}
    assert results.keys()==set(names)-missing
    title="Time to a defect score"
    caption="Same-GPU Full / candidate. Intervals resample 100 images by dataset and label, keeping both rounds together."
    fig,ax=frame(names,title,caption,"Latency ratio     ·     below 1× is slower")
    lo=min(float(r[k+"_lo"]) for k in ("p50","p95") for r in rows)
    hi=max(float(r[k+"_hi"]) for k in ("p50","p95") for r in rows)
    step=.025 if max(1.,hi)-min(lo,1.)<=.21 else .05
    left=floor(min(lo,1.)/step)*step-step*.45
    right=ceil(max(hi,1.)/step)*step+step*.65
    ax.set_xlim(left,right)
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:g}×"))
    ax.axvline(1,color="#476473",lw=1.3,zorder=1)
    for j,m in enumerate(names):
        if m in missing:
            ax.text(left+step*.25,j,"No eligible pair after retries",color=MUTED,va="center",fontsize=10)
            continue
        r=results[m]
        for color,k,y,shape in ((TEAL,"p50",j-.148,"o"),(BROWN,"p95",j+.148,"s")):
            value=float(r["both_"+k+"_ratio"])
            l,h=[float(r[k+"_"+p]) for p in ("lo","hi")]
            ax.hlines(y,l,h,color=color,lw=2.1,zorder=3)
            ax.vlines([l,h],y-.06,y+.06,color=color,lw=1.2,zorder=3)
            ax.scatter([value],[y],s=42,marker=shape,edgecolors="white",linewidths=.7,color=color,zorder=4)
            position,align,offset=(h,"left",7) if h+step*.92<right else (l,"right",-7)
            ax.annotate(f"{k.upper()}  {value:.3f}×",(position,y),xytext=(offset,0),textcoords="offset points",
                        va="center",ha=align,color=color,fontsize=9.5,fontweight="bold")
    fig.savefig(folder/"decision.png",facecolor="white",metadata={"Software":"E006 Efficiency"})
    plt.close(fig)


def cost(folder):
    rows=[r for r in read(folder,"ledger.csv") if r["branch"]=="all" and r["clock"]=="wall"
          and r["dataset"]=="pool"]
    assert len(rows)==4
    groups=[("bank_transfer","Bank H2D","#3273aa"),("patch_search","Patch search","#006b67"),
            ("other_search","Other retrieval","#67b7a5"),("selection","Selection","#df8332"),
            ("other","Other routing","#98a8b5")]
    fig,ax=frame([r["method"] for r in rows],"What consumes the prefill savings?",
                 "Bars add all routing stages. Each diamond marks that pair’s mean saving in LM prefill and full-sequence projection.",
                 "Mean per request (ms)     ·     independent segmented runs, 100 images per arm")
    fig.subplots_adjust(top=.67)
    handles=[Patch(facecolor=c,label=l) for _,l,c in groups]
    handles.append(Line2D([],[],marker="D",color="none",markerfacecolor=DARK,markeredgecolor="white",markersize=8,
                          label="LM + projection saved"))
    fig.legend(handles=handles,ncol=6,frameon=False,fontsize=9.4,columnspacing=1.55,handlelength=1.35,
               loc="center left",bbox_to_anchor=(.028,.734))
    totals=[float(r["routing"]) for r in rows]
    savings=[float(r["language_saved"]) for r in rows]
    ax.set_xlim(0,ceil(max(totals+savings)*1.12/10)*10)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    for j,row in enumerate(rows):
        v={k:float(row[k]) for k in ("bank_transfer","patch_search","selection")}
        v["other_search"]=float(row["search"])-v["patch_search"]
        v["other"]=sum(float(row[k]) for k in ("features","risk","dispatch","gather"))
        assert abs(sum(v.values())-totals[j])<1e-6 and min(v.values())>0
        base=0.
        for k,_,color in groups:
            ax.barh(j,v[k],left=base,height=.49,color=color,linewidth=0)
            base+=v[k]
        ax.plot(savings[j],j,"D",ms=8,mec="white",mew=1.05,mfc=DARK)
        ax.annotate(f"{savings[j]:.1f}",(savings[j],j),xytext=(0,10),textcoords="offset points",
                    ha="center",va="bottom",fontsize=9.3,color=DARK)
        ax.annotate(f"{totals[j]:.1f}",(totals[j],j),xytext=(6,0),textcoords="offset points",va="center",
                    ha="left",fontweight="bold",color=DARK,fontsize=10.3)
    fig.savefig(folder/"routing.png",facecolor="white",metadata={"Software":"E006 Efficiency"})
    plt.close(fig)


def render(folder):
    speed(folder)
    cost(folder)
    print("rendered",matplotlib.__version__,flush=True)

"""Read the direct same-question contrasts and plot opposing net changes across the two cohorts."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path

from real_quality_figures import BLUE, GREEN, GRID, INK, METHODS, MUTED, ORANGE, base, configure, finish, require
from timed_tables import pinned


def contrasts(path, expected):
    report = json.loads(pinned(path/'summary.json', expected))
    require(report['schema'] == 'e001-resize-pairs-v1' and report['scope'] == 'independent', 'Wrong aggregate')
    data = {}
    for part in report['tables']['quality']:
        stream = StringIO(pinned(path/part['file'], part['sha256']).decode())
        records = list(csv.DictReader(stream))
        require(len(records) == part['rows'], 'Missing rows')
        for r in records:
            if [r[k] for k in ('sample','task','projection','rule')] != ['design','all','last','generated']:
                continue
            key = r['candidate'], r['visibility']
            require(key not in data and r['bootstrap_draws'] == '2000', 'Duplicate or unpaired comparison')
            data[key] = r
    result = []
    for tag, label in METHODS:
        for d, k in ((3,192), (8,72)):
            group = [data[f'{tag}-{d}', side] for side in ('visible','normal','all')]
            rz, = {r['resize'] for r in group}
            require([int(r['n']) for r in group] == [278,288,566], 'Wrong eligible groups')
            events = [int(r['net']) for r in group]
            require(sum(events[:2]) == events[2] and all(int(r['wrong_to_right']) - int(r['right_to_wrong'])
                    == int(r['net']) for r in group), 'Different net movement')
            interval = [float(group[2][k]) for k in ('lo_pp','delta_pp','hi_pp')]
            require(abs(interval[1] - 100*events[-1]/566) < 1e-8, 'Incorrect full-sample change')
            result.append((label,k,{'resize-0.8':532, 'resize-0.9':616, 'resize-1':672}[rz],events,interval))
    require(len(data) == 48, 'Unregistered arm')
    return result


def plot(items, path):
    fig = base('与冻结尺度相比，哪一侧多答对了题',
               '末位投影，严格生成。选格减直接缩放。中间三栏为答对题数变化，右侧为总体准确率差及实物配对 95% 区间。',
               '方法名蓝色为无库，绿色使用正常库。条形蓝增橙减。参考为对齐边长，672 即 Full。尺度由计时校准冻结，等时另看复测。',8.4)
    boxes = fig.add_gridspec(1,5,left=.04,right=.954,top=.785,bottom=.112,
                             width_ratios=[2.18,1.13,1.13,.7,1.88],wspace=.12)
    axs = [fig.add_subplot(boxes[0,k]) for k in range(5)]
    for i,(ax,label) in enumerate(zip(axs, ('方法      /      保留行    /    参考','可见 278 题','正常 288 题','净变化','总体 566 题（百分点）'))):
        ax.set_ylim(15.99,-.69)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_title(label,size=11.2,color=INK,weight='bold',pad=9)
        if i in (1,2,4):
            ax.axvline(0, color='#8296A8',lw=.95,ls='--')
            if i == 4:
                ax.set(xlim=(-5,5),xticks=(-4,-2,0,2,4))
            else:
                ax.set(xlim=(-26,26),xticks=(-20,0,20))
            ax.grid(axis='x',color=GRID,lw=.65,zorder=-3)
        else:
            ax.set(xlim=(0,1),xticks=[])
        ax.axhline(9.67, color='#9AAEBB',lw=1)
    for i,(method,k,ref,net,interval) in enumerate(items):
        y = i + (.34 if i>=10 else 0)
        color = GREEN if i>=10 else BLUE
        if i%2 == 0:
            for ax in axs:
                ax.axhspan(y-.48,y+.48,fc='#F1F6F8',zorder=-4)
            axs[0].text(.01,y,method,color=color,weight='bold',va='center',fontsize=10.5)
        axs[0].text(.62,y,str(k),ha='right',va='center',fontsize=10.4)
        axs[0].text(.975,y,str(ref)+' px',ha='right',va='center',fontsize=10.4,color=MUTED)
        for axis,n in zip(axs[1:3],net[:2]):
            paint = BLUE if n>0 else ORANGE
            axis.barh(y,n,color=paint,height=.34,alpha=.9,zorder=3)
            axis.text(n+(1 if n>0 else -1),y,f'{n:+d}',ha='left' if n>0 else 'right',
                      va='center',fontsize=9.3,color=paint,weight='bold')
        axs[3].text(.5,y,f'{net[2]:+d}' if net[2] else '0',ha='center',va='center',weight='bold')
        lo,delta,hi = interval
        require(-5<=lo<=hi<=5 and -5<=delta<=5 and max(map(abs,net[:2]))<=20,'Scale would clip data')
        axs[-1].plot([lo,hi],[y,y],color=color,lw=1.6)
        axs[-1].plot(delta,y,marker='o' if k==192 else 's',color=color,mec='white',mew=.65,ms=6.3)
    finish(fig,path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--fonts',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    configure(args.fonts)
    require(not args.output.exists(), 'Use a new file')
    plot(contrasts(args.source,args.sha256),args.output)

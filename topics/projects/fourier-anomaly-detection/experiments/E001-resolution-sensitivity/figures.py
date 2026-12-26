"""Draw the E001 figures from ID-free CSVs with the Python standard library."""
import argparse
import csv
from html import escape
import math
from pathlib import Path

INK, MUTED, GRID = '#15334A', '#435B70', '#DDE5EC'
TEAL, ORANGE, VIOLET, BLUE = '#006C63', '#B34D16', '#7153A2', '#3366A1'
COLORS = dict(L=TEAL, M=TEAL, H=TEAL, U=ORANGE, S=VIOLET, Half=BLUE, N=BLUE)
NAMES = dict(sheet_metal='Sheet Metal', fabric='Fabric', rice='Rice', vial='Vial',
             can='Can', fruit_jelly='Fruit Jelly', wallplugs='Wall Plugs', walnuts='Walnuts',
             bottle_cap='Bottle cap', mint='Mint', usb_adaptor='USB adaptor')
REAL = ['bottle_cap', 'mint', 'usb_adaptor']
ORDER = dict(P2a=['sheet_metal', 'fabric', 'bottle_cap'],
             P2b=['sheet_metal', 'fabric', 'rice', 'vial']+REAL,
             P3=['can', 'fruit_jelly', 'wallplugs', 'walnuts']+REAL)


class SVG:
    def __init__(self, w, h, title):
        self.s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"'
                  f' role="img"><title>{escape(title)}</title><rect width="100%" height="100%" fill="white"/>',
                  '<g font-family="Arial, DejaVu Sans, sans-serif">']
        self.txt(32, 39, title, 26, INK, True)

    def txt(self, x, y, s, size=15, color=INK, bold=False, anchor='start'):
        self.s.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{700 if bold else 400}"'
                      f' text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>')

    def line(self, x1, y1, x2, y2, color=GRID, w=1):
        self.s.append(f'<path d="M{x1:g},{y1:g} L{x2:g},{y2:g}" stroke="{color}" stroke-width="{w}"/>')

    def dot(self, x, y, color, r=5):
        self.s.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r}" fill="{color}" stroke="white" stroke-width="1.4"/>')

    def marker(self, x, y, arm):
        color = COLORS[arm]
        if arm in 'LMH':
            self.dot(x,y,color,6)
        elif arm == 'U':
            self.s.append(f'<path d="M{x:g},{y-9:g} l9,9 -9,9 -9,-9Z" fill="none" stroke="{color}" stroke-width="2.4"/>')
        elif arm == 'S':
            self.line(x-6,y-6,x+6,y+6,color,3)
            self.line(x-6,y+6,x+6,y-6,color,3)
        elif arm == 'N':
            self.s.append(f'<rect x="{x-5:g}" y="{y-5:g}" width="10" height="10" fill="{color}"/>')
        else:
            self.s.append(f'<path d="M{x:g},{y-7:g} l7,12 -14,0Z" fill="white" stroke="{color}" stroke-width="2"/>')

    def save(self, path):
        path.write_text('\n'.join(self.s+['</g></svg>\n']), encoding='utf-8')


def read(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def curves(tables, out, stage):
    scores = {(r['category'], r['arm']):r for r in read(tables/'scores.csv')
              if r['stage'] == stage and r['ref'] == 'M' and r['support'] == 'ref'
              and r['layer'] == '16' and r['status'] == 'passed'}
    clock = {(r['scope'], r['arm']):1000*float(r['p50']) for r in read(tables/'timing.csv')
             if r['stage'] == stage and r['mode'] == 'vision' and r['scope'] in ORDER[stage]}
    early = stage == 'P2a'
    max_ms = max(clock.values())
    width = 380
    x_end = 100*math.ceil(1.06*max_ms/100) if early else 10**(math.ceil(4*math.log10(max_ms*1.08))/4)
    x_min = 0 if early else min(50, min(clock.values())*.82)
    y_end = min(1, math.ceil(5*max(float(r['tiny_recall']) for r in scores.values())+.3)/5) if early else 1
    title = {'P2a':'First three classes', 'P2b':'Development set', 'P3':'Confirmation set'}[stage]
    svg = SVG(1180 if early else 1560, 576 if early else 1140, f'E001   /   {stage}     {title}')
    axis = 'linear' if early else 'log'
    svg.txt(32, 68, f'Qwen2.5-VL-7B   ·   Block 16   ·   Fixed M reference   ·   Tiny recall (%) vs. visual score P50 (ms, {axis} scale)',17,MUTED)
    for i, cat in enumerate(ORDER[stage]):
        ox, oy = 32 + i % 4 * width, 109 + i // 4 * 506
        dataset = 'Real-IAD' if cat in REAL else 'MVTec AD 2'
        svg.txt(ox,oy,NAMES[cat],21,INK,True)
        svg.txt(ox+345,oy,dataset,14,MUTED,False,'end')
        x0, x1, y0, y1 = ox+44, ox+336, oy+27, oy+193
        def x(ms):
            fraction = ms/x_end if early else math.log(ms/x_min)/math.log(x_end/x_min)
            return x0+(x1-x0)*fraction
        for j in range(5):
            y = y1 - (y1-y0)*j/4
            svg.line(x0,y,x1,y)
            svg.txt(x0-11,y+5,round(100*y_end*j/4),14,MUTED,False,'end')
        ticks = [x_end*i/4 for i in range(5)] if early else [100,300,1000,3000,10000,30000,100000]
        for ms in ticks:
            if ms>x_end:
                break
            svg.line(x(ms),y1,x(ms),y1+5,MUTED)
            svg.txt(x(ms),y1+21,f'{ms:g}' if ms<1000 else f'{ms/1000:g}k',14,MUTED,False,'middle')
        svg.line(x0,y0,x0,y1,MUTED)
        svg.line(x0,y1,x1,y1,MUTED)
        points = {}
        for arm in COLORS:
            key = cat, arm
            if key in clock and key in scores:
                points[arm] = x(clock[key]), y1-(y1-y0)*float(scores[key]['tiny_recall'])/y_end
        for a,b in [('L','M'),('M','H')]:
            svg.line(*points[a], *points[b], TEAL, 2.5)
        for arm, (px,py) in points.items():
            svg.marker(px,py,arm)
        for dx, text in [(60,'Arm'),(132,'ms'),(204,'Tiny'),(275,'FP'),(349,'Px AP')]:
            svg.txt(ox+dx,oy+249,text,14,MUTED,True,'end')
        svg.line(ox,oy+259,ox+350,oy+259)
        for n, arm in enumerate(a for a in COLORS if (cat,a) in scores):
            r = scores[cat,arm]
            latency = clock.get((cat,arm))
            line = oy+282+n*27
            svg.marker(ox+10,line-5,arm)
            svg.txt(ox+29,line,arm,15,COLORS[arm],True)
            values = (f'{latency:.0f}' if latency else '—', r['tiny_detected']+'/'+r['tiny'],
                      r['false_positives']+'/'+r['normal'], f"{100*float(r['pixel_ap']):.2f}")
            for dx, value in zip((132,204,275,349),values):
                svg.txt(ox+dx,line,value,16,INK,False,'end')
    if early:
        svg.line(32,526,1140,526)
        svg.txt(32,556,'Tiny = detected / tiny cases     ·     FP = false alarms / normals     ·     Px AP in %     ·     U = M enlarged to H     ·     S = square warp',16,MUTED)
    else:
        ox, oy = 32+3*width, 615
        svg.txt(ox,oy,'Reading the curves',21,INK,True)
        for j,(a,txt) in enumerate([('L','Low'),('M','Medium'),('H','High, direct'),('U','Medium enlarged to H'),
                                    ('S','Square warp'),('Half','Half source dimensions'),('N','Native source pixels')]):
            y = oy+43+31*j
            svg.marker(ox+9,y-6,a)
            svg.txt(ox+32,y,a,16,COLORS[a],True)
            svg.txt(ox+94,y,txt,16)
        for j,line in enumerate(['Tiny = detected / tiny cases','FP = false alarms / normals','Px AP = original-grid pixel AP (%)',
                                 'Times exclude reference building.','Square sources use M for S.']):
            svg.txt(ox,oy+287+j*29,line,16,MUTED)
    svg.save(out/(stage+'-curves.svg'))


def intervals(tables, out):
    summary = {(r['pair'], r['scope'], r['metric']): r for r in read(tables/'macro.csv') if r['stage']=='P3'}
    keys = ['H-M','H-U','L-M']
    scopes = ['a2', 'real', 'equal_dataset']
    svg = SVG(1310, 794, 'E001   /   P3     Paired effects of resolution on the confirmation set')
    svg.txt(32,70,'Candidate minus reference, percentage points   ·   95% paired intervals over 2,000 stratified group resamples',17,MUTED)
    branches = [('16','Visual score   ·   Block 16','pixel_ap','Pixel AP'), ('lang','Yes / No   ·   Logit margin','image_ap','Image AP')]
    for j,(metric,title) in enumerate([('tiny_recall','Tiny recall'), ('fpr','False positive rate'), ('ap','AP')]):
        start = 219+354*j
        entries = [summary[f'{b}/{k}',s,ap if metric=='ap' else metric] for b,_,ap,_ in branches for k in keys for s in scopes]
        limit = max(abs(float(r[v])) for r in entries for v in ('lo','hi') if r[v])
        scale = max(1,math.ceil(limit*100/5))*5
        centre, half = start+84, 78
        def coord(val):
            return centre+100*half*float(val)/scale
        for i,(b,heading,ap,ap_label) in enumerate(branches):
            top = 113+i*329
            if not j:
                svg.txt(32,top,heading,18,INK,True)
            svg.txt(start+169,top,ap_label if metric=='ap' else title,17,INK,True,'end')
            svg.txt(start+344,top,'Δ   [95% CI]',14,MUTED,False,'end')
            for label,dx in [(f'−{scale}',-half),('0',0),(f'+{scale}',half)]:
                svg.txt(centre+dx,top+21,label,12,MUTED,False,'middle')
            svg.line(centre,top+27,centre,top+293,'#8FA0AC',1.2)
            for m,k in enumerate(keys):
                y = top+46+m*89
                if not j:
                    svg.txt(32,y+29,k.replace('-',' − '),17,INK,True)
                if m:
                    svg.line(start-2,y-19,start+344,y-19)
                for n,s in enumerate(scopes):
                    name = ['AD 2','Real-IAD','Equal mean'][n]
                    line = y+n*25
                    color = [BLUE,VIOLET,TEAL][n]
                    if not j:
                        svg.txt(109,line+5,name,14,color,n==2)
                    r = summary[f'{b}/{k}',s,ap if metric=='ap' else metric]
                    x = coord(r['delta'])
                    if r['lo']:
                        svg.line(coord(r['lo']),line,coord(r['hi']),line,color,2.4)
                    svg.dot(x,line,color,5)
                    def fmt(v):
                        val = round(100*float(v),1)
                        return f'{val:+.1f}' if val else '0.0'
                    label = fmt(r['delta'])+'   ['+fmt(r['lo'])+', '+fmt(r['hi'])+']' if r['lo'] else fmt(r['delta'])
                    svg.txt(start+344,line+5,label,14,INK,n==2,'end')
    svg.txt(32,770,'Equal mean weights the two datasets equally. Reference images and calibration sets are fixed. Lower false positive rates are better.',15,MUTED)
    svg.save(out/'P3-effects.svg')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tables', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    available = {r['stage'] for r in read(args.tables/'scores.csv')}
    for stage in ORDER:
        if stage in available:
            curves(args.tables, args.out, stage)
    if 'P3' in available:
        intervals(args.tables, args.out)

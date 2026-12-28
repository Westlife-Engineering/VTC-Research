"""One portable comparison figure from the small CSV, no server files required."""
import argparse
import csv
from hashlib import sha256
from html import escape
from math import ceil, isfinite
from pathlib import Path
from xml.etree import ElementTree

INK, SUB, TEAL, BLUE, RULE = '#15334a','#516b7c','#007d71','#3d659b','#dce6ec'
LEGACY = ('P61-160510','R69-MAD')
NETS = {'d5m':'MLP-512','d5t':'Transformer-320'}
GROUPS = (
    ('T22','From file to text','Includes ZIP access, byte checks and JPEG decoding. All systems prefetch normal features after image decoding.',4),
    ('T18','Same-request prefetch','From RGB. All four systems request normal features from pinned host memory before encoding the query.',4),
    ('T23','One query at 448 px','From RGB. All systems encode one image per request. Two-image prompts use GPU-resident normal features.',6),
    ('T24','One query at 672 px','From RGB. Query-only prompts without adapters. All reference features used for selection are already on the GPU.',4),
)


def caption(row):
    name = row['arm']
    key,route = name.split('.')[:2]
    if route in LEGACY:
        return route, BLUE
    if key=='none' and route=='wide':
        return 'wide, one normal',TEAL
    if key=='none' and route=='full':
        return ('Full, one image' if not int(row['kr']) else 'Full, two images'), INK
    return NETS[key]+'  /  '+route,TEAL


def figure(rows, source):
    blocks = []
    for group,heading,detail,size in GROUPS:
        arms = [r for r in rows if r['group']==group]
        if len({r['arm'] for r in arms})!=len(arms) or len(arms)!=size:
            raise ValueError('arm coverage '+group)
        for r in arms:
            values = [float(r[k]) for k in ('ttft_p50_ms','e2e_p50_ms','e2e_p95_ms','requests_per_s')]
            if (not all(isfinite(x) and x>0 for x in values) or not values[0]<=values[1]<=values[2]
                    or int(r['n'])!=192 or int(r['requests'])!=576 or not 0<=int(r['correct'])<=192
                    or r['suite']!=('file' if group=='T22' else 'wall')):
                raise ValueError('wrong measurement boundary')
        blocks.append((group,heading,detail,arms))
    max_ms = max(float(r['e2e_p95_ms']) for *_,arms in blocks for r in arms)
    limit = ceil(max_ms/100)*100
    x0, length, width = 434, 512, 1496
    height = 156+sum(74+40*len(arms) for *_,arms in blocks)+94
    title = 'How long does a complete answer take?'
    desc = ('Each block is a separate experiment. Lines run from median first ID to median text '
            'completion and its 95th percentile. First-choice quality uses 192 distinct questions. '
            'Source arms.csv SHA-256 '+source)
    z = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
         f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc" xml:lang="en">',
         f'<title id="title">{title}</title><desc id="desc">{desc}</desc>',
         '<g font-family="Arial,Helvetica,DejaVu Sans,sans-serif">']

    def txt(x,y,value,size=17,color=INK,anchor='start',bold=False):
        z.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                 f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(str(value))}</text>')

    def box(x,y,w,h,color):
        z.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')

    def dot(x,y,r,color,fill):
        z.append(f'<circle cx="{x:.2f}" cy="{y}" r="{r}" stroke="{color}" stroke-width="2" fill="{fill}"/>')

    box(0,0,width,height,'white')
    txt(28,42,title,32,INK,bold=True)
    txt(width-28,39,'REAL-IAD     /     E001     /     RTX 3090     /     B1',17,SUB,'end',True)
    txt(29,76,'192 questions, three repeats each. Compare systems within the same block.',19,SUB)
    dot(858,70,4,BLUE,'white')
    txt(872,76,'First ID, P50',17)
    dot(1010,70,6,BLUE,BLUE)
    txt(1024,76,'Complete text, P50',17)
    box(1213,62,2,16,BLUE)
    txt(1226,76,'Complete text, P95',17)
    box(28,96,width-56,1,RULE)
    txt(28,130,'System',17,SUB,bold=True)
    txt(291,130,'px',17,SUB,'end',True)
    txt(401,130,'Q + R',17,SUB,'end',True)
    for tick in range(0,limit+1,100 if limit<=800 else 200):
        txt(round(x0+length*tick/limit),130,str(tick),15,SUB,'middle')
    for at,key in [(1032,'First'),(1126,'P50'),(1218,'P95'),(1333,'Req/s'),(1467,'QA / 192')]:
        txt(at,130,key,17,SUB,'end',True)
    y=146
    for group,heading,detail,arms in blocks:
        box(24,y,width-48,44,'#edf4f6')
        txt(38,y+29,group,18,TEAL,bold=True)
        txt(97,y+29,heading,19,INK,bold=True)
        txt(396,y+29,detail,17,SUB)
        y+=49
        for tick in range(0,limit+1,100 if limit<=800 else 200):
            box(x0+length*tick/limit,y,1,40*len(arms),RULE)
        for row in arms:
            name,col = caption(row)
            txt(30,y+26,name,16,col,bold=True)
            txt(291,y+26,row['side'],17,SUB,'end')
            text = row['kq']+(' + '+row['kr'] if int(row['kr']) else '')
            txt(401,y+26,text,17,INK,'end')
            ms = [float(row[k]) for k in ('ttft_p50_ms','e2e_p50_ms','e2e_p95_ms')]
            first,mid,tail = [x0+length*v/limit for v in ms]
            box(x0,y+18,first-x0,4,'#cfdee5')
            box(first,y+17,mid-first,6,col)
            box(mid,y+19,tail-mid,2,col)
            box(tail-1,y+12,2,16,col)
            dot(first,y+20,4,col,'white')
            dot(mid,y+20,6,col,col)
            for axis,v in zip((1032,1126,1218),ms):
                txt(axis,y+26,f'{v:.1f}',18,INK if axis==1126 else SUB,'end',axis==1126)
            txt(1333,y+26,format(float(row['requests_per_s']),'.2f'),18,INK,'end')
            txt(1467,y+26,row['correct'],18,INK,'end')
            y+=40
        y+=25
    box(28,y,width-56,1,RULE)
    txt(29,y+32,'Times in ms. Q and R count query and normal-image tokens sent to the language model. A blank R means a query-only prompt.',17,SUB)
    txt(29,y+62,'QA counts correct first options. Rates use total text-completion time. Different image sizes, prompts and normal banks can all change results.',17,SUB)
    z.append('</g></svg>')
    svg = '\n'.join(z)+'\n'
    ElementTree.fromstring(svg)
    return svg


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=Path(__file__).resolve().parents[1]/'results'/'timing')
    f = p.parse_args().folder
    path = f/'arms.csv'
    with path.open(encoding='utf-8',newline='') as rows:
        svg = figure(list(csv.DictReader(rows)),sha256(path.read_bytes()).hexdigest())
    target = f/'overview.svg'
    if target.exists():
        if target.read_text()!=svg:
            raise ValueError('figure differs from source table')
    else:
        with target.open('x',encoding='utf-8') as out:
            out.write(svg)
    print(target.name,sha256(svg.encode()).hexdigest())


if __name__=='__main__':
    main()

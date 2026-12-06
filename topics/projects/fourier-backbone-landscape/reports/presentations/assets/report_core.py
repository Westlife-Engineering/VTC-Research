from pathlib import Path
import re
import os
from math import ceil
from io import BytesIO
import fitz
from PIL import Image, ImageFont
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.oxml.xmlchemy import OxmlElement
from pptx.oxml.ns import qn

A = Path(__file__).resolve().parent
REPORT = A.parent
TOPIC = REPORT.parents[1]
MLLM = Path(os.environ.get('VTC_MLLM_HOME', TOPIC.parents[3] / 'MLLM'))
ART = MLLM / 'wiki/assets/diagrams'
PDF = MLLM / 'raw/papers/efficiency/context-compression'
BLUEPRINT = (REPORT/'Fourier-Braco-PPT-Blueprint.md').read_text(encoding='utf-8-sig')
PAGES = {int(n): content for n,content in re.findall(r'^### P(\d+)｜(.*?)(?=^### P\d+｜|^## 3\.|\Z)',BLUEPRINT,re.M|re.S)}
OUT = REPORT/'Fourier_Braco_VTC_Report.pptx'
BG='F8FAFC'; WH='FFFFFF'; EDGE='E2E8F0'; INK='0F172A'; GR='475569'; LIGHT='F1F5F9'
BLUE='2563EB'; BL='EFF6FF'; TEAL='0D9488'; TL='F0FDFA'; GN='15803D'; GL='DCFCE7'
RD='DC2626'; RL='FEE2E2'; AM='92400E'; AL='FEF3C7'; NAVY='173668'; MUT='64748B'
TOTAL_SLIDES = 22
W=13.333; H=7.5; X=.55; R=W-X; CW=R-X
deck=Presentation();deck.slide_width=Inches(W);deck.slide_height=Inches(H)
deck.core_properties.title='频域视觉 Token 压缩（VTC）前沿调研与对比汇报'
deck.core_properties.subject='Fourier Compressor 与 Braco'
deck.core_properties.author='VTC Research'
U=Inches
def rgb(s): return RGBColor.from_string(s)
def fill(obj,value): obj.fill.solid();obj.fill.fore_color.rgb=rgb(value)
def shape(s,x,y,w,h,color=WH,border=None,kind=MSO_SHAPE.ROUNDED_RECTANGLE,rad=.08):
    z=s.shapes.add_shape(kind,U(x),U(y),U(w),U(h));fill(z,color)
    for eff in z._element.xpath('.//a:effectRef'):eff.set('idx','0')
    if border: z.line.color.rgb=rgb(border);z.line.width=Pt(.75)
    else: z.line.fill.background()
    if kind==MSO_SHAPE.ROUNDED_RECTANGLE:
        z.adjustments[0]=min(.49,rad/max(.01,min(w,h)))
    return z
def rect(s,x,y,w,h,c):return shape(s,x,y,w,h,c,kind=MSO_SHAPE.RECTANGLE)
def style(run,size,c,bold=False,latin='Segoe UI'):
    run.font.name=latin;run.font.size=Pt(size);run.font.bold=bool(bold);run.font.color.rgb=rgb(c)
    pr=run._r.get_or_add_rPr()
    for tag,face in [('a:ea','Microsoft YaHei'),('a:cs',latin)]:
        el=pr.find(qn(tag))
        if el is None:el=OxmlElement(tag);pr.append(el)
        el.set('typeface',face)
    pr.set('lang','zh-CN');pr.set('altLang','en-US')
def typeset(tf,content,size,c=INK,bold=False,align='left',val='middle',pad=(0,0,0,0),wrap=True,ls=1.13):
    tf.clear();tf.word_wrap=wrap;tf.auto_size=MSO_AUTO_SIZE.NONE
    tf.margin_left,tf.margin_top,tf.margin_right,tf.margin_bottom=[U(x) for x in pad]
    tf.vertical_anchor={'top':MSO_ANCHOR.TOP,'middle':MSO_ANCHOR.MIDDLE,'bottom':MSO_ANCHOR.BOTTOM}[val]
    for i,line in enumerate(content.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.alignment={'left':PP_ALIGN.LEFT,'center':PP_ALIGN.CENTER,'right':PP_ALIGN.RIGHT}[align]
        p.space_before=Pt(0);p.space_after=Pt(2 if i<len(content.split('\n'))-1 else 0);p.line_spacing=ls
        for v in re.split(r'(\*\*.*?\*\*|\x60[^\x60]+\x60)',line):
            if not v: continue
            strong=v.startswith('**') and v.endswith('**');code=v.startswith(chr(96)) and v.endswith(chr(96))
            full=v[2:-2] if strong else v[1:-1] if code else v
            subs={'Kᵦ':'Kb','hᵥ':'hv','U꜀':'UC','Pᵦ':'Pb','Uᵦ':'UB','Pₛ':'PS','Kᵣ':'Kr'}
            chunks=re.split('('+ '|'.join(subs)+r'|[\w./-]+\.(?:sh|py|jsonl|md)|LOW_IDCT=False|post_concat_norm=False|_spatial_residuals|--idct true|reserve=12)',full)
            for token in filter(None,chunks):
                chars=subs.get(token)
                for pos,part in enumerate(chars if chars else [token]):
                    run=p.add_run();run.text=part.replace(chr(96),'')
                    monospaced=code or bool(re.search(r'\.(?:sh|py|jsonl|md)$|^(?:LOW_IDCT|post_concat_norm|_spatial|--idct|reserve=)',token))
                    style(run,size,c,bold or strong,'Consolas' if monospaced else 'Segoe UI')
                    if chars and pos:run._r.get_or_add_rPr().set('baseline','-25000')
def text(s,x,y,w,h,v,size=12,c=INK,bold=False,align='left',val='middle',**kw):
    b=s.shapes.add_textbox(U(x),U(y),U(w),U(h));typeset(b.text_frame,v,size,c,bold,align,val,**kw);return b
def pill(s,x,y,w,h,label,bg,fg,sz=10,bold=True):
    b=shape(s,x,y,w,h,bg,rad=h/2);typeset(b.text_frame,label,sz,fg,bold,'center',ls=1.0);return b
def card(s,x,y,w,h,title,body,accent=BLUE,sz=12,title_sz=13.5,body_color=GR,top_rule=True):
    shape(s,x,y,w,h,WH,EDGE,rad=.06)
    if top_rule:
        rect(s,x+.20,y+.15,.36,.032,accent)
        ty=y+.23; by=y+.60
    else:
        ty=y+.14; by=y+.52
    text(s,x+.20,ty,w-.40,.34,title,title_sz,INK,True,ls=1.05)
    text(s,x+.20,by,w-.40,max(.2,h-(by-y)-.12),body,sz,body_color,val='top',ls=1.15)
def band(s,x,y,w,h,msg,bg=BL,fg=NAVY,sz=11.8,border=None):
    b=shape(s,x,y,w,h,bg,border=border,rad=.06);typeset(b.text_frame,msg,sz,fg,pad=(.18,.04,.18,.04),ls=1.15);return b
def new(n,title='',sub=''):
    s=deck.slides.add_slide(deck.slide_layouts[6]); fill(s.background,BG)
    if n==1:
        return s
    chapter=1 if n<5 else 2 if n<9 else 3 if n<15 else 4 if n<18 else 5
    ch=['','01 · 赛道全景','02 · FOURIER COMPRESSOR','03 · BRACO','04 · 横向对比','05 · 深度探索与新思路'][chapter]
    accent=TEAL if chapter==3 else BLUE
    text(s,X,.12,3.4,.22,ch,9.5,accent,True,ls=1.0)
    text(s,R-1,.11,1,.22,f'{n} / {TOTAL_SLIDES}',9.5,MUT,False,'right',ls=1.0)
    if title:text(s,X,.36,CW,.42,title,22.5,INK,True,ls=1.04)
    if sub:text(s,X,.79,CW,.24,sub,11.2,GR,ls=1.06)
    return s
def footer(s,v):
    rect(s,X,7.043,CW,.009,EDGE);text(s,X,7.083,CW,.26,v,8.5,MUT,wrap=False,ls=1.0)
def imagefit(s,p,x,y,w,h):
    with Image.open(p) as im: iw,ih=im.size
    scale=min(w/iw,h/ih);ww=iw*scale;hh=ih*scale
    return s.shapes.add_picture(str(p),U(x+(w-ww)/2),U(y+(h-hh)/2),U(ww),U(hh))
def photo(s,p,x,y,w,h):
    shape(s,x,y,w,h,WH,EDGE,rad=.06);return imagefit(s,p,x+.08,y+.06,w-.16,h-.12)
def label(s,x,y,w,txt,c=GR):text(s,x,y,w,.28,txt,11.0,c,True,ls=1.0)
def clean(t):
    t=t.replace('<br>','\n').replace(r'V\*','V*').replace('*(绿)*','').replace('*(红)*','')
    t=re.sub(r'(?<!\*)\*(?!\*)([^\n*]+?)\*(?!\*)',r'\1',t)
    for a,b in [(r'\log','log'),(r'\cdot','·'),(r'\times','×'),(r'\!',''),(r'\sim','≈'),('^2','²'),('^4','⁴'),('^3','³'),('h_v','hᵥ'),('K_b','Kᵦ')]:t=t.replace(a,b)
    return t.replace('$','').replace('Nlog N','N log N').strip()
def tables(n):
    groups=re.findall(r'(?:^\|.*\|\s*\n)+',PAGES[n],re.M)
    return [[[clean(c) for c in row.strip().strip('|').split('|')] for row in g.strip().splitlines() if not re.match(r'^\|\s*:?-',row)] for g in groups]
def cell_border(cell,name,color,sz=.5):
    pr=cell._tc.get_or_add_tcPr();ln=OxmlElement('a:'+name);ln.set('w',str(int(sz*12700)))
    sf=OxmlElement('a:solidFill');col=OxmlElement('a:srgbClr');col.set('val',color);sf.append(col);ln.append(sf);pr.append(ln)
def table(s,x,y,w,h,rows,weights,heights=None,fs=10.5,centers=(),tints=None,delta=None,theme=NAVY):
    n=len(rows);nc=len(weights);assert all(len(r)==nc for r in rows),rows
    z=s.shapes.add_table(n,nc,U(x),U(y),U(w),U(h));tb=z.table
    for col,wt in zip(tb.columns,weights):col.width=U(w*wt/sum(weights))
    hv=heights or [1]*n
    for i,row in enumerate(rows):
        tb.rows[i].height=U(h*hv[i]/sum(hv))
        for j,v in enumerate(row):
            ce=tb.cell(i,j);bg=theme if i==0 else (tints or {}).get(i,WH if i%2 else 'F4F7FA')
            ce.vertical_anchor=MSO_ANCHOR.MIDDLE
            fill(ce,bg);ce.margin_left=U(.065);ce.margin_right=U(.065);ce.margin_top=U(.012);ce.margin_bottom=U(.012)
            color=WH if i==0 else INK
            if delta==j and i:color=RD if '-' in v or '−' in v else GN
            typeset(ce.text_frame,v,fs if i else min(fs,10.5),color,i==0,'center' if j in centers else 'left',pad=(.065,.012,.065,.012),ls=1.06)
            for axis in ('lnL','lnR','lnT','lnB'):cell_border(ce,axis,EDGE if i else theme)
    return tb
def notes(s,body):s.notes_slide.notes_text_frame.text=body
def pdfclip(name,index,area,out):
    with fitz.open(PDF/name) as pdf:pdf[index].get_pixmap(dpi=300,clip=fitz.Rect(*area),alpha=False).save(A/out)
def formula_file(name,expr,fontsize=16):
    os.environ['MPLCONFIGDIR']=str(A/'mpl-cache')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(1,.4),dpi=300);FigureCanvasAgg(fig)
    fig.patch.set_alpha(0);fig.text(0,0,'$'+expr+'$',fontsize=fontsize,color='#173668')
    dest=A/(name+'.png');fig.savefig(dest,dpi=300,transparent=True,bbox_inches='tight',pad_inches=.035);return dest
def formula(s,name,expr,x,y,w,h,fontsize=16):return imagefit(s,formula_file(name,expr,fontsize),x,y,w,h)
def arr(s,x,y,w=.25,h=.20,c=BLUE):return shape(s,x,y,w,h,c,kind=MSO_SHAPE.RIGHT_ARROW)

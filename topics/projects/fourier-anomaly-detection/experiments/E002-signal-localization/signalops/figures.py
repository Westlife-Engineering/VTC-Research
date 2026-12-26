"""SVG plots are deterministic functions of the sealed E002 tables."""
from html import escape
import math

from .provenance import ARMS, BASE

NAMES = dict(zip(BASE, (
    'Sobel 梯度','曲率','局部离差','高斯残差','差分高斯','色度偏离',
    '同态滤波','三带 Fourier','局部 DCT','Haar','幅谱白化','谱残差',
    '单演相位','方向纹理','跨窗谱峭度','保护环 CFAR','局部 RX','低秩背景',
    '非局部图残差','周期预测','点状极性','双环对比','线状累积','重采样残差',
    '直接差','配准差','光度校正差','局部谱减','方向分布差','正常块匹配',
    '局部容错差','结构相似性')))
CATEGORIES = {'sheet_metal':'Sheet Metal','fabric':'Fabric','rice':'Rice','vial':'Vial',
              'mint':'Mint','usb_adaptor':'USB Adaptor','bottle_cap':'Bottle Cap',
              'can':'Can','fruit_jelly':'Fruit Jelly','wallplugs':'Wall Plugs','walnuts':'Walnuts'}
TEAL, BLUE, DARK, MUTED, RULE = '#007668','#3850a4','#122a37','#536472','#dbe2e5'


def number(x, signed=False):
    if not math.isfinite(x):
        return '—'
    if abs(x)<.00005:
        x=0
    return (f'{100*x:+.2f}' if signed else f'{100*x:.2f}').replace('-', '−')


class SVG:
    def __init__(self, width, height, title, desc):
        self.blocks=[
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
            '<style>text{font-family:"Noto Sans CJK SC","Microsoft YaHei","WenQuanYi Zen Hei",sans-serif;font-variant-numeric:tabular-nums}</style>',
            '<rect width="100%" height="100%" fill="white"/>']
    def text(self,x,y,t,size=15,color=DARK,weight=400,align='start'):
        self.blocks.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{align}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(str(t))}</text>')
    def line(self,x1,y1,x2,y2,color=RULE,weight=1):
        self.blocks.append(f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" fill="none" stroke="{color}" stroke-width="{weight}" stroke-linecap="round"/>')
    def dot(self,x,y,r,color):
        self.blocks.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="white" stroke-width="1.3"/>')
    def save(self,path):
        path.write_text('\n'.join(self.blocks+['</svg>','']),encoding='utf-8')


def curves(table, family, file, ceiling):
    methods=[m for m in BASE if m[0]==family]
    label='单图 Q' if family=='Q' else '单参考 R'
    title=f'{label} · 逐方法的四档覆盖率'
    sample=table[['tiny_images_scored','tiny_groups_scored']].drop_duplicates()
    assert len(sample)==1
    n,g=sample.iloc[0]
    subtitle=f'P2b   /   两库等权   /   {n} 张微小图、{g} 个独立组   /   每张图至多 10% 面积'
    w,h=1176,140+195*(len(methods)//4)
    svg=SVG(w,h,title,subtitle)
    svg.text(30,40,title,26,DARK,700)
    svg.text(30,73,subtitle,16,MUTED)
    svg.text(w-32,42,'L   →   M   →   H   →   N',18,DARK,700,'end')
    svg.text(w-32,73,f'各图纵轴共用 0–{ceiling}%   ·   数字为覆盖率 %',15,MUTED,400,'end')
    svg.line(30,94,w-30,94,DARK,1.5)
    data=table.set_index(['method','arm'],verify_integrity=True)
    color=TEAL if family=='Q' else BLUE
    for j,m in enumerate(methods):
        x0,y0=30+(j%4)*284,112+(j//4)*195
        svg.text(x0,y0+18,m,17,color,700)
        svg.text(x0+52,y0+18,NAMES[m],17,DARK,600)
        xs=[x0+20+72*t for t in range(4)]
        rates=[float(data.loc[(m,a),'coverage'])*100 for a in ARMS]
        ys=[y0+127-v/ceiling*78 for v in rates]
        for height in (49,88,127):
            svg.line(x0+8,y0+height,x0+248,y0+height)
        for i in range(3):
            svg.line(xs[i],ys[i],xs[i+1],ys[i+1],color,2.8)
        for x,y,a,v in zip(xs,ys,ARMS,rates):
            svg.dot(x,y,4.5,color)
            svg.text(x,y-10,f'{v:.1f}',14,DARK,600,'middle')
            svg.text(x,y0+153,a,14,MUTED,500,'middle')
        if j%4!=3:
            svg.line(x0+265,y0+4,x0+265,y0+154)
    svg.text(30,h-20,'每条线跟踪同一个基础算子。四档是离散的有效输入尺寸，横向间隔不代表像素数相等。',15,MUTED)
    svg.save(file)


def forest(dev, confirm, file):
    title='冻结复核 · 频域候选相对简单对手的覆盖差'
    subtitle='P3   /   两库等权   /   类内按组配对重抽 2,000 次   /   8 项同时推断'
    svg=SVG(1250,648,title,subtitle)
    svg.text(36,45,title,26,DARK,700)
    svg.text(36,79,subtitle,16,MUTED)
    series=confirm.set_index(['family','arm'],verify_integrity=True)
    previous=dev.set_index(['family','arm'],verify_integrity=True)
    lo=min(-5,5*math.floor(20*min(0,confirm.coverage_simultaneous_low.min(),confirm.coverage_delta.min())))
    hi=max(5,5*math.ceil(20*max(0,confirm.coverage_simultaneous_high.max(),confirm.coverage_delta.max())))
    xx=lambda n: 362+(n-lo)/(hi-lo)*370
    for x,label,alignment in [(36,'档位','start'),(110,'候选 / 对手','start'),(310,'开发 Δ','end'),(546,'复核 Δ 及其区间（百分点）','middle'),
                               (797,'复核 Δ','end'),(920,'同时区间','middle'),(1109,'漏窗 Δ','end'),(1206,'结论','end')]:
        svg.text(x,123,label,15,MUTED,600,alignment)
    svg.line(34,139,1216,139,DARK)
    for pos in range(int(lo),int(hi)+1,10 if hi-lo>40 else 5):
        svg.line(xx(pos),149,xx(pos),535)
        svg.text(xx(pos),559,str(pos).replace('-','−'),14,MUTED,400,'middle')
    svg.line(xx(0),149,xx(0),535,DARK,1.5)
    if (0-lo)%(10 if hi-lo>40 else 5):
        svg.text(xx(0),559,'0',14,DARK,500,'middle')
    for j,key in enumerate([(f,a) for f in 'QR' for a in ARMS]):
        row=series.loc[key]
        before=previous.loc[key]
        assert (row.candidate,row.opponent)==(before.candidate,before.opponent)
        col=TEAL if key[0]=='Q' else BLUE
        y=169+j*47+(13 if j>=4 else 0)
        if j==4:
            svg.line(35,y-30,1216,y-30)
        svg.text(36,y+6,'  ·  '.join(key),16,col,700)
        svg.text(110,y+6,f'{row.candidate} / {row.opponent}',16,DARK,500)
        svg.text(310,y+6,number(before.coverage_delta,True),16,MUTED,400,'end')
        left,right=row.coverage_simultaneous_low,row.coverage_simultaneous_high
        if math.isfinite(left) and math.isfinite(right):
            svg.line(xx(100*left),y,xx(100*right),y,col,1.8)
            svg.line(xx(100*row.coverage_ci_low),y,xx(100*row.coverage_ci_high),y,col,6)
            label='['+number(left,True)+',  '+number(right,True)+']'
        else:
            label='—'
        svg.dot(xx(100*row.coverage_delta),y,6,col)
        svg.text(797,y+6,number(row.coverage_delta,True),16,DARK,600,'end')
        svg.text(920,y+6,label,15,DARK,400,'middle')
        svg.text(1109,y+6,number(row.miss_delta,True),16,MUTED,400,'end')
        passed=row.confirmation=='confirmed'
        svg.text(1206,y+6,'确认' if passed else '未确认',16,col if passed else MUTED,700 if passed else 400,'end')
    svg.line(35,576,1216,576)
    svg.line(42,600,104,600,DARK,1.8)
    svg.line(56,600,91,600,DARK,6)
    svg.dot(73,600,6,DARK)
    svg.text(125,605,'圆点为复核差值，粗线为单项 95% 区间，细线为 Bonferroni 家族 95% 同时区间。',15,MUTED)
    svg.text(36,631,'差值均为候选减对手，单位为百分点。确认需同时区间下界大于 0，且微小图完全漏窗率不升。',15,MUTED)
    svg.save(file)

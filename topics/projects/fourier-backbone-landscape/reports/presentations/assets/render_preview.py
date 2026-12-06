from pathlib import Path
import json
import sys
from PIL import Image, ImageDraw, ImageFont
import win32com.client
A=Path(__file__).resolve().parent
p=A.parent/'Fourier_Braco_VTC_Report.pptx'
preview=A/'preview'
preview.mkdir(exist_ok=True)
app=win32com.client.DispatchEx('PowerPoint.Application')
# Open read-only, without a presentation window. Never modify another presentation.
pres=app.Presentations.Open(str(p),ReadOnly=True,Untitled=False,WithWindow=False)
slide_count=pres.Slides.Count
audit=[]
def check(sh,tf,key,cell=False):
    if not tf.HasText:return
    rg=tf.TextRange
    left=rg.BoundLeft;top=rg.BoundTop;right=left+rg.BoundWidth;bottom=top+rg.BoundHeight
    x,y=(0,0) if cell else (sh.Left,sh.Top)
    over=[round(x-left,2),round(y-top,2),round(right-x-sh.Width,2),round(bottom-y-sh.Height,2)]
    if cell:
        # For a vertically centered cell, COM reports the text rectangle about its
        # own middle anchor. Compare cell dimensions to the measured glyph block.
        if rg.BoundWidth>sh.Width+2 or rg.BoundHeight>sh.Height+2:
            audit.append([key,[round(rg.BoundWidth-sh.Width,2),round(rg.BoundHeight-sh.Height,2)],rg.Text])
        return
    # PowerPoint includes hanging punctuation and a trailing glyph advance in BoundWidth.
    if max(over[0],over[2])>7.2 or max(over[1],over[3])>2.0:audit.append([key,over,rg.Text])
try:
    for sl in pres.Slides:
        n=sl.SlideIndex
        sl.Export(str(preview/f'P{n:02}.png'),'PNG',1920,1080)
        for sh in sl.Shapes:
            if sh.HasTable:
                for i in range(1,sh.Table.Rows.Count+1):
                    for j in range(1,sh.Table.Columns.Count+1):
                        ce=sh.Table.Cell(i,j).Shape
                        check(ce,ce.TextFrame,f'P{n} table {i},{j}',cell=True)
            elif sh.HasTextFrame:
                check(sh,sh.TextFrame,f'P{n} {sh.Name}')
finally:
    pres.Close()
    if app.Presentations.Count==0:app.Quit()
(preview/'text_bounds.json').write_text(json.dumps(audit,ensure_ascii=False,indent=1),encoding='utf-8')
for start in range(1,slide_count+1,4):
    sheet=Image.new('RGB',(1600,920),'#cbd5e1')
    for i,n in enumerate(range(start,min(start+4,slide_count+1))):
        with Image.open(preview/f'P{n:02}.png') as im:
            im.thumbnail((795,447));sheet.paste(im,(i%2*800,i//2*460))
    sheet.save(preview/f'check_{start:02}.jpg',quality=90)
print('Slides:',slide_count,'text bounds findings:',len(audit))


from report_core import *
from zipfile import ZipFile
from pptx.enum.shapes import MSO_SHAPE_TYPE
from hashlib import sha256
from io import BytesIO

p=Presentation(OUT)
assert len(p.slides)==TOTAL_SLIDES
assert (p.slide_width,p.slide_height)==(U(W),U(H))
counts=[]
for i,s in enumerate(p.slides,1):
    seen=[]
    for z in s.shapes:
        if z.has_table:
            seen.extend(c.text for c in z.table.iter_cells())
        if z.has_text_frame:seen.append(z.text)
        if z.shape_type==MSO_SHAPE_TYPE.PICTURE:
            with Image.open(BytesIO(z.image.blob)) as im:
                assert abs((z.width/z.height)/(im.width/im.height)-1)<1e-4,(i,z.name)
        assert z.left>=0 and z.top>=0 and z.left+z.width<=p.slide_width+3 and z.top+z.height<=p.slide_height+3,(i,z.name)
    if i > 1:
        assert f'{i} / {TOTAL_SLIDES}' in seen
    else:
        assert not any(re.fullmatch(r'\d+ / \d+', t) for t in seen)
    for t in seen:
        assert not re.search(r'\*\*|\\(?:operatorname|mathcal|sqrt|cdot|text|times|log)|\$\$',t),(i,t)
    native=[z.table for z in s.shapes if z.has_table]
    counts.append(len(native))
    if i in (2,3,6,8,10,12,15,17,18):
        for t,source in zip(native,tables(i)):
            assert len(source)==len(t.rows) and len(source[0])==len(t.columns)
            for ri,row in enumerate(source):
                for j,expected in enumerate(row):
                    actual=t.cell(ri,j).text
                    # Line wrapping and typography may change; all numbers in every cell must match.
                    nums=lambda v: re.findall(r'[+\-]?\d+(?:\.\d+)?',v)
                    assert nums(expected)==nums(actual),(i,ri,j,expected,actual)
assert sum(counts)==10
cht=next(z.chart for z in p.slides[7].shapes if z.has_chart)
assert [list(ser.values) for ser in cht.series]==[[.9,.7,1.,.7,-2.4],[2.9,.5,7.7,3.4,-5.]]
assert cht.value_axis.minimum_scale==-6 and cht.value_axis.maximum_scale==8
for ser in cht.series:assert not ser.invert_if_negative and ser.data_labels.show_value
required = {
    5: [A/f'fourier_{name}_detail.png' for name in ('spectrum', 'perturb', 'morph')],
    6: [A/'fourier_fig4.png'], 9: [A/'braco_fig1a.png', A/'braco_fig1_frontier.png'],
    10: [ART/'braco/01-architecture-overview.png'], 13: [A/'braco_ablations_clean.png'],
    16: [TOPIC/'reports/figures/task-retention.png'],
}
for n, paths in required.items():
    embedded = [z.image.blob for z in p.slides[n-1].shapes if z.shape_type == MSO_SHAPE_TYPE.PICTURE]
    assert all(path.read_bytes() in embedded for path in paths), n
for n in (20, 21):
    assert not any(z.shape_type == MSO_SHAPE_TYPE.PICTURE for z in p.slides[n-1].shapes), n
assert len(p.slides[19]._element.xpath('.//p:cxnSp')) >= 10
assert counts[17] == 1
cells=[z for z in p.slides[14].shapes if z.has_text_frame and z.text in ('冻结','全参','无参数','LoRA') and z.shape_type==MSO_SHAPE_TYPE.AUTO_SHAPE]
assert len(cells)==20
assert [z.text for z in cells]==['冻结','冻结','冻结','冻结','全参','全参','全参','无参数','无参数','无参数','全参','全参','全参','全参','全参','冻结','全参','冻结','LoRA','全参']
for f in ['fourier_fig4.png','braco_fig1a.png','braco_fig1_frontier.png','fourier_dct.png','fourier_idct.png','braco_compressibility.png','braco_learnability.png','braco_residual.png']:
    with Image.open(A/f) as im:assert round(im.info['dpi'][0])==300
with ZipFile(OUT) as z:
    assert z.testzip() is None
    assert any(name.startswith('ppt/embeddings/') for name in z.namelist())
print('Verified 22 slides, 10 native tables, 1 native chart with two editable series, 20 training-state capsules, image provenance / aspect ratios, 300 dpi crops and equations, all table numeric strings, and package integrity.')


"""NP01. Score generated answers separately from token margins."""
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment

# Icon read directly on the panel contact sheet in query order, not computed from target classes.
ICONS='BOBOCCOBCOOO' 'BCCBBBOCBOBO' 'OCBBBCBOCBOO' 'CBCBCBCOOOCC'
PANEL_DIGEST='d6f954a898f2bc230f7aa51570013255c5724b64fa41a7f0febbe68079ff940f'
COLORS='BOC'

def geometry(im):
    a=np.array(im)
    assert a.shape==(1600,800,3)
    y,x,_=a.shape
    def mid(l,h):
        return a[round(y*l):round(y*h),round(x*.46):round(x*.54)].astype(float)
    return dict(body=np.median(mid(.69,.72),axis=(0,1)).tolist(),
                neck=float(mid(.14,.17).mean()),
                sticker=float(mid(.51,.57).mean()))

def norm(t):
    return t.strip().lower().removesuffix('.')

def parse(records):
    a,b,c,d=records
    for x in records:
        assert len(x['scores'])==5 and np.isfinite(x['scores']).all() and len(x['tokens'])>0
    hi,lo,em,word=[norm(x['raw']) for x in records]
    valid={'yes','no'}
    direction={('yes','no'):'high',('no','yes'):'low',('yes','yes'):'both',('no','no'):'neither'}.get((hi,lo),'invalid')
    def margin(k):
        return k['scores'][0]-k['scores'][1]
    return dict(high=hi,low=lo,empty=em,free=word,direction=direction,
                valid=sum(s in valid for s in [hi,lo,em]),high_z=margin(a),low_z=margin(b),empty_z=margin(c),
                diff=margin(a)-margin(b),free_z=d['scores'][2]-d['scores'][3])

def pairs(rows):
    hi=[i for i,r in enumerate(rows) if r['fill']=='high']
    lo=[i for i,r in enumerate(rows) if r['fill']=='low']
    same=[(i,j) for i in hi for j in lo if rows[i]['icon']==rows[j]['icon']]
    cross=[(i,j) for i in hi for j in lo if rows[i]['icon']!=rows[j]['icon']]
    sets=dict(all=same+cross,same=same,cross=cross,near=[],far=[])
    for icon in COLORS:
        h=[i for i in hi if rows[i]['icon']==icon]
        l=[j for j in lo if rows[j]['icon']==icon]
        assert 0<len(h)<=len(l)
        sets[icon]=[(i,j) for i in h for j in l]
        d=np.array([[np.linalg.norm(np.subtract(rows[i]['body'],rows[j]['body'])) for j in l] for i in h])
        for name in ('near','far'):
            a,b=linear_sum_assignment(d,maximize=name=='far')
            sets[name].extend((h[i],l[j]) for i,j in zip(a,b,strict=True))
    return sets

def levels(z,pairs):
    assert pairs and np.isfinite(z).all()
    d=np.array([z[i]-z[j] for i,j in pairs])
    wins=int((d>0).sum())
    ties=int((d==0).sum())
    return dict(pairs=len(d),wins=wins,ties=ties,auc=(wins+.5*ties)/len(d))

def actual(rows,arm):
    get=lambda k:[r['answers'][arm] for r in rows if r['fill']==k]
    hi,lo,em=map(get,['high','low','empty'])
    non=hi+lo
    correct_high=sum(r['direction']=='high' for r in hi)
    correct_low=sum(r['direction']=='low' for r in lo)
    cnt=Counter(r['direction'] for r in non)
    words=Counter(r['free'] for r in non)
    return dict(method=arm,n_high=len(hi),n_low=len(lo),n_empty=len(em),valid=sum(t['valid'] for t in non+em),
                high_yes=sum(t['high']=='yes' for t in hi),low_yes=sum(t['low']=='yes' for t in lo),
                right_high=correct_high,right_low=correct_low,joint=correct_high+correct_low,
                pred_high=cnt['high'],pred_low=cnt['low'],both=cnt['both'],neither=cnt['neither'],bad=cnt['invalid'],
                high_or_low_free=words['high']+words['low'],
                free_high=sum(t['free']=='high' for t in hi),free_low=sum(t['free']=='low' for t in lo),
                free_empty=sum(t['free']=='empty' for t in em),empty_yes=sum(t['empty']=='yes' for t in em),
                nonempty_no=sum(t['empty']=='no' for t in non))

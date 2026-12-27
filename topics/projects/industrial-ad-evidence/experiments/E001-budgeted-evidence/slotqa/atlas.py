"""OC00. Balance by frozen source classes. Reopen only public LOCO development items."""
from collections import Counter
from io import BytesIO
import numpy as np
from PIL import Image
from scipy import ndimage
from common import OUT,save,sha,expired
from locofields.data import fields,queries,load_rgb
from locofields.freeze import dump
from multitask.release import D
from scorecard import parents,read,table
from targetpoint.inventory import box

TOP='missing_top_label'
BOTTOM='missing_bottom_label'
SWAP='swapped_labels'
SETS={'normal':(), 'top':(TOP,), 'bottom':(BOTTOM,), 'both':(BOTTOM,TOP), 'swap':(SWAP,)}

def audit(r):
    result=[]
    for m in r['masks']:
        b=(D/'images'/m['id']).read_bytes()
        assert sha(b)==m['sha256']
        with Image.open(BytesIO(b)) as im:
            x=np.asarray(im)
            label,=m['labels']
            a=x>0
            assert im.size==(r['width'],r['height']) and a.sum()==label['pixels']
            assert (x[a]==label['value']).all()
            comp,k=ndimage.label(a,np.ones((3,3)))
            bb=[box(comp==i) for i in range(1,k+1)]
            result.append(dict(name=label['name'],code=label['value'],regions=bb,area=int(a.sum())))
    assert sorted(set(m['name'] for m in result))==r['names']
    return result

def main():
    ids=parents()
    assert read(ids[1])['inputs'][3]==ids[0]
    rows=[r for r in fields(ids[0]) if r['category']=='juice_bottle']
    q={r['ticket']:r for r in queries(ids[0])}
    raw=[];stats=[]
    for key,names in SETS.items():
        g=sorted([r for r in rows if tuple(r['names'])==names],key=lambda r:r['ticket'])
        assert len(g)==(94 if key=='normal' else 12)
        g=g[:12]
        board=Image.new('RGB',(6*220,2*440))
        for i,r in enumerate(g):
            expired()
            assert r['kind']==('good' if key=='normal' else 'logical_anomalies')
            d=audit(r)
            raw.append(dict(group=key,index=i+1,ticket=r['ticket'],id=r['id'],names=r['names'],mf=r['mf'],mu=r['mu'],
                     width=r['width'],height=r['height'],masks=d))
            with load_rgb(q[r['ticket']]) as im:
                assert im.size==(r['width'],r['height'])
                im.thumbnail((220,440),Image.Resampling.LANCZOS)
                board.paste(im,(i%6*220,i//6*440))
        board.save(OUT/(key+'.png'))
        sub=raw[-12:]
        stats.append(dict(group=key,n=len(g),mf=sum(r['mf'] for r in g),mu=sum(r['mu'] for r in g),
             width=g[0]['width'],height=g[0]['height'],mask_files=sum(len(x['masks']) for x in sub),
             components=sum(len(m['regions']) for x in sub for m in x['masks'])))
    table('panel.csv',stats)
    z=sorted(x['ticket'] for x in raw)
    assert len(set(z))==len(z)==60
    save('summary.json',dict(inputs=ids,atlas=dump('atlas',raw),queries=dump('queries',[q[t] for t in z])))
if __name__=='__main__':main()

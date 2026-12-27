"""NP01. Independently inspect the fixed colour proxies before reading model outputs."""
import numpy as np
from collections import Counter
from common import read_jsonl,parent_file,save
from locofields.data import load_rgb
from locofields.freeze import dump
from liquidqa.measure import geometry,pairs,levels,ICONS,COLORS,PANEL_DIGEST
from liquidqa.panel import load
from scorecard import parents,read,table

def main():
    ids=parents()
    assert read(ids[0])['inputs_digest']==PANEL_DIGEST
    rows=[]
    for r,t,c in zip(load(ids[0]),read_jsonl(parent_file(ids[0],'targets.jsonl')),ICONS,strict=True):
        assert t['ticket']==r['ticket']
        with load_rgb(r) as im:
            rows.append(dict(**t,icon=c,**geometry(im)))
    gs=pairs(rows)
    merged=[]
    for c in COLORS:
        for y in ('high','low','empty'):
            items=[r for r in rows if (r['icon'],r['fill'])==(c,y)]
            body=np.median([r['body'] for r in items],axis=0)
            merged.append(dict(icon=c,fill=y,n=len(items),r=body[0],g=body[1],b=body[2],
                neck_min=min(x['neck'] for x in items),neck_max=max(x['neck'] for x in items)))
    table('intensity.csv',merged)
    table('distance.csv',[dict(subset=k,pairs=len(ij),
            rgb_gap=float(np.mean([np.linalg.norm(np.subtract(rows[i]['body'],rows[j]['body'])) for i,j in ij])),
            neck_auc=levels([r['neck'] for r in rows],ij)['auc']) for k,ij in gs.items()])
    save('summary.json',dict(inputs=ids,rows=dump('visual',rows),order=ICONS))
if __name__=='__main__':main()

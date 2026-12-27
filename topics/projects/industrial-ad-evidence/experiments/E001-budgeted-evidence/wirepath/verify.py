"""OI00. Human inspection of each contact sheet, no model outputs. Color sanity check on center strip."""
from collections import Counter
import numpy as np
from common import save,sha,parent_file,read_jsonl
from locofields.freeze import dump
from locofields.data import load_rgb
from scorecard import parents,read,table

# Color, visible rows at each connector (equal for all 25), occupied row on left then right.
MANUAL='B332 R524 R543 B313 Y221 Y212 R532 B323 Y221 Y221 Y221 R521 B332 B313 Y221 Y212 B332 R523 R542 B321 B313 R534 R542 Y212 B321'.split()
COLOR={'R':'red','Y':'yellow','B':'blue'}
LOCK='0421c4ba080d2ac09973158f96a9f64a7309ae5a962ac898720df189dcb62b0d'

def color_band(im):
    a=np.asarray(im,dtype=float)[180:670,815:885]
    r,g,b=a.transpose(2,0,1)
    area={'R':int(((r-g>60)&(r-b>60)&(g-b<48)).sum()),
          'Y':int(((g-b>72)&(r-b>72)&(r-g<64)).sum()),
          'B':int(((b-r>35)&(b-g>18)).sum())}
    return max(area,key=area.get),area

def main():
    uid=parents()[0]
    h=read(uid)
    p=parent_file(uid,'context.jsonl')
    assert sha(p.read_bytes())==h['context']==LOCK
    for i in range(5):parent_file(uid,f'sheet{i}.jpg')
    labels=[]
    for u,q,c in zip(read_jsonl(p),read_jsonl(parent_file(uid,'queries.jsonl')),MANUAL,strict=True):
        k,n,l,r=c
        n,l,r=map(int,[n,l,r])
        assert q['ticket']==u['ticket'] and min(l,r)>=1 and max(l,r)<=n
        with load_rgb(q) as im: pred,area=color_band(im)
        labels.append(dict(**u,color=COLOR[k],L=n,R=n,left=l,right=r,agree=pred==k,area=area))
    assert len(labels)==25
    counts=[];pairs=[]
    for col in sorted(COLOR.values()):
        g=[r for r in labels if r['color']==col]
        pc=Counter((r['left'],r['right']) for r in g)
        pairs.extend(dict(color=col,left=l,right=r,n=z) for (l,r),z in sorted(pc.items()))
        counts.append(dict(color=col,n=len(g),mf=sum(x['mf'] for x in g),mu=sum(x['mu'] for x in g),
                   rgb_agree=sum(x['agree'] for x in g),widths=','.join(str(z) for z in sorted({x['L'] for x in g})),
                   nonmatching=sum(x['left']!=x['right'] for x in g),
                   constant_pair=max(pc.values()),constant_left=max(Counter(x['left'] for x in g).values()),
                   constant_right=max(Counter(x['right'] for x in g).values())))
    table('panel.csv',counts);table('endpoints.csv',pairs)
    save('summary.json',dict(inputs=[uid],labels=dump('labels',labels),n=len(labels)))
if __name__=='__main__':main()
